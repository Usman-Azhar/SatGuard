"""SAT-Guard ground-station monitor for a Raspberry Pi (replay demo).

The Pi plays the ground station. It reads a prediction file produced on the
laptop (results/preds/<tag>/<dataset>_final.csv) and replays it window by
window, as if each 5-minute window had just arrived from the satellite. It
shows every result in the terminal and on a small web page.

IMPORTANT (say this in the report): this is a REPLAY of saved results. The AI
models are NOT running on the Pi. It uses only the Python standard library so
it fits in the 512 MB of a Pi 3A+.

Run:
    python3 ground_station.py --file test_final.csv --speed 2 --port 8000
Then open  http://<pi-ip>:8000  in a browser on the same Wi-Fi.
"""
import argparse
import csv
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

STATE = {"rows": [], "shown": 0, "total": 0, "done": False}   # shared data
LOCK = threading.Lock()

PAGE = """<!doctype html><html><head><meta charset="utf-8">
<title>SAT-Guard Ground Station</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 body{font-family:Arial,sans-serif;background:#0f172a;color:#e2e8f0;margin:0;padding:16px}
 h1{margin:0 0 4px 0;font-size:22px} .sub{color:#94a3b8;margin-bottom:14px;font-size:13px}
 .top{display:flex;gap:14px;flex-wrap:wrap;margin-bottom:14px}
 .card{background:#1e293b;border-radius:10px;padding:14px;min-width:150px}
 .big{font-size:34px;font-weight:bold} .lbl{font-size:12px;color:#94a3b8}
 table{width:100%;border-collapse:collapse;font-size:13px;background:#1e293b;border-radius:10px}
 th,td{padding:6px 8px;text-align:left;border-bottom:1px solid #334155}
 .Low{color:#4ade80}.Medium{color:#fbbf24}.High{color:#f87171;font-weight:bold}
 tr.alert{background:#3b1d24}
</style></head><body>
<h1>SAT-Guard Ground Station</h1>
<div class="sub">Replay of saved model predictions (models are not running on this device)</div>
<div class="top">
 <div class="card"><div class="lbl">Latest risk</div><div class="big" id="risk">-</div></div>
 <div class="card"><div class="lbl">Latest class</div><div class="big" id="cls" style="font-size:18px">-</div></div>
 <div class="card"><div class="lbl">Windows received</div><div class="big" id="cnt">0</div></div>
 <div class="card"><div class="lbl">Alerts so far</div><div class="big" id="alerts">0</div></div>
</div>
<table><thead><tr><th>Sat. time</th><th>Predicted</th><th>True</th><th>Risk</th><th>Score</th><th>Reason</th></tr></thead>
<tbody id="rows"></tbody></table>
<script>
function fmt(t){var m=Math.floor(t/60);return Math.floor(m/60)+"h "+(m%60)+"m"}
async function tick(){
 try{
  var d=await (await fetch("/data.json")).json();
  document.getElementById("cnt").textContent=d.shown+" / "+d.total;
  document.getElementById("alerts").textContent=d.alerts;
  var last=d.rows[0];
  if(last){var r=document.getElementById("risk");r.textContent=last.risk_level;r.className="big "+last.risk_level;
   document.getElementById("cls").textContent=last.pred_label;}
  var tb=document.getElementById("rows");tb.innerHTML="";
  d.rows.forEach(function(x){
   var tr=document.createElement("tr");if(x.pred_label!="normal")tr.className="alert";
   [fmt(x.start_time),x.pred_label,x.true_label,x.risk_level,x.risk_score,x.reason].forEach(function(v,i){
    var td=document.createElement("td");td.textContent=v;if(i==3)td.className=x.risk_level;tr.appendChild(td)});
   tb.appendChild(tr)});
 }catch(e){}
}
setInterval(tick,1000);tick();
</script></body></html>"""


def read_rows(path):
    """Read the final prediction file with the csv module."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    need = {"start_time", "true_label", "pred_label", "risk_score", "risk_level", "reason"}
    if not rows or not need.issubset(rows[0].keys()):
        raise SystemExit(f"{path}: wrong or empty file. Needs columns {sorted(need)}")
    return rows


def replay(rows, speed, limit):
    """Release one window every `speed` seconds and print it."""
    for r in rows[:limit] if limit else rows:
        time.sleep(speed)
        with LOCK:
            STATE["rows"].insert(0, r)
            STATE["rows"] = STATE["rows"][:25]       # keep the latest 25 only
            STATE["shown"] += 1
            if r["pred_label"] != "normal":
                STATE["alerts"] = STATE.get("alerts", 0) + 1
        flag = "ALERT" if r["pred_label"] != "normal" else "ok   "
        print(f"[{flag}] t={float(r['start_time']):>8.0f}s  pred={r['pred_label']:<22}"
              f" risk={r['risk_level']:<6} {r['reason']}", flush=True)
    STATE["done"] = True
    print("Replay finished.", flush=True)


class Handler(BaseHTTPRequestHandler):
    """Serve the page and a small JSON feed."""

    def do_GET(self):
        if self.path == "/data.json":
            with LOCK:
                body = json.dumps({"rows": STATE["rows"], "shown": STATE["shown"],
                                   "total": STATE["total"],
                                   "alerts": STATE.get("alerts", 0)}).encode()
            ctype = "application/json"
        else:
            body, ctype = PAGE.encode(), "text/html; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):       # keep the terminal clean
        pass


def main():
    p = argparse.ArgumentParser(description="SAT-Guard ground-station replay monitor")
    p.add_argument("--file", required=True, help="a <dataset>_final.csv file")
    p.add_argument("--speed", type=float, default=2.0, help="seconds between windows")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--start", type=int, default=0, help="first window row to replay")
    p.add_argument("--limit", type=int, default=0, help="max windows (0 = all)")
    args = p.parse_args()

    rows = read_rows(args.file)[args.start:]
    STATE["total"] = min(len(rows), args.limit) if args.limit else len(rows)
    threading.Thread(target=replay, args=(rows, args.speed, args.limit), daemon=True).start()
    print(f"Open http://<pi-ip>:{args.port} in a browser. Ctrl+C to stop.", flush=True)
    HTTPServer(("0.0.0.0", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()