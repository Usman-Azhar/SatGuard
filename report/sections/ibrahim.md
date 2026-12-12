# 3. Problem Statement and Significance

## 3.1 Problem statement

A satellite stays in contact with a ground station. It sends down telemetry, which is a stream of sensor readings such as voltage, current and temperature. The ground station sends up commands that tell the satellite what to do. Both of these links can go wrong in two different ways.

The first is a natural fault. A sensor can freeze and keep reporting the same value, a reading can shift by a fixed amount, or the battery can slowly overheat. In these cases one telemetry channel behaves strangely, but the commands are normal.

The second is a cyberattack. An attacker can flood the satellite with commands, replay old commands that were recorded earlier, or send fake sensor values to hide what is really happening (false-data injection). These attacks usually leave signs in the command traffic, such as commands from an unknown source, repeated sequence numbers, or commands sent when no ground station should be in contact. A false-data injection can also change two telemetry channels at the same time.

A common traditional method is to check telemetry with fixed limits, known as out-of-limit checking: if a value goes above or below a set number, an alarm is raised [4]. This simple method has three problems. First, satellite readings rise and fall naturally during every orbit, so the limits must be wide, and small faults stay inside them. Second, fixed limits only look at telemetry and ignore the command link. Third, they can say that something is wrong, but not whether it is a fault or an attack. This difference matters, because a fault needs an engineering fix while an attack needs a security response, such as blocking the command link.

The problem this project solves is therefore: build a system that watches both the telemetry and the command traffic of a satellite, checks every 5-minute window, and decides whether the window is normal, one of two natural faults, or one of three cyberattacks. For every alert, the system also gives a risk score from 0 to 100 and a short reason in plain words, so an operator can understand the decision.

## 3.2 Significance

Satellites are used for internet access, navigation, weather forecasting, banking and defence, so a failure can affect many people at once. Cyberattacks on satellite networks are a real threat. On 24 February 2022, an attack on the Viasat KA-SAT network sent destructive commands to tens of thousands of customer modems. The modems lost access to the network, causing outages in Ukraine and across Europe, and Viasat had to ship about 30,000 replacement modems [1].

Detecting problems in telemetry is also hard by itself. The data has many channels, it is noisy, and real anomalies are rare. The European Space Agency has published a benchmark of real satellite telemetry and reports that new methods are still needed to meet operators' needs [2]. Checking this data by hand is slow, error-prone and depends on the people doing it [3].

This project shows how machine learning can help. It combines a digital twin, which predicts what each sensor should read, with models that learn normal command behaviour. By looking at both links together, the system can catch problems that fixed limits miss and can tell natural faults apart from attacks. The data in this project is simulated, so the results show what the method can do, not how it would perform on a real satellite.

## References for this section

[1] Viasat, "KA-SAT Network cyber attack overview," Viasat, 2022. https://www.viasat.com/perspectives/corporate/2022/ka-sat-network-cyber-attack-overview/

[2] K. Kotowski et al., "European Space Agency Benchmark for Anomaly Detection in Satellite Telemetry," arXiv:2406.17826, 2024. https://arxiv.org/abs/2406.17826

[3] B. Ruszczak, K. Kotowski, D. Evans and J. Nalepa, "The OPS-SAT benchmark for detecting anomalies in satellite telemetry," arXiv:2407.04730, 2024. https://arxiv.org/abs/2407.04730

[4] "A Hierarchical Ensemble Pipeline for Anomaly Detection in ESA Satellite Telemetry," arXiv:2605.06681, 2026. https://arxiv.org/abs/2605.06681
