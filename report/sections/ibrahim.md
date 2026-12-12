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


# 4. Related Work

## 4.1 Anomaly detection in satellite telemetry

The oldest and most common way to check satellite telemetry is out-of-limit checking, where each sensor has a fixed upper and lower limit and an alarm is raised when a value crosses it [4]. It is simple and easy to explain, but it misses faults that stay inside the limits. In this project, a version of this method is used as the baseline that the full system is compared against.

Later work used prediction-based methods. Hundman et al. trained a neural network on NASA spacecraft telemetry to predict the next value of each channel, and raised an alarm when the gap between the predicted and the real value became too large [5]. Our digital twin follows the same idea: it predicts what each sensor should read, and the difference (the residual) shows when something is wrong.

A major problem in this field has been the lack of real, labelled satellite data. The European Space Agency released the ESA Anomalies Dataset and the ESA-ADB benchmark, which contain years of real telemetry from ESA missions with anomalies marked by engineers [2]. Their tests showed that common anomaly detection methods still do not fully meet the needs of operators. Ruszczak et al. released a similar labelled dataset from the OPS-SAT CubeSat mission and compared 30 machine learning methods on it [3]. These datasets only contain telemetry, not command traffic, which is why this project uses a simulator for the command link.

## 4.2 Machine learning methods used in this project

Random Forest, introduced by Breiman, builds many decision trees on random parts of the data and combines their votes [6]. It works well on tabular features, handles unbalanced classes when the classes are weighted, and shows which features were most useful. We use it to recognise known command attacks (flooding and replay) and as the final fusion model.

XGBoost, introduced by Chen and Guestrin, also uses many decision trees, but builds them one after another so that each new tree corrects the mistakes of the previous ones [7]. It often gives very good results on tabular data, so we compare it with Random Forest on the command attacks.

Isolation Forest, introduced by Liu, Ting and Zhou, finds anomalies by splitting the data at random [8]. Unusual points are easier to separate from the rest, so they are isolated after fewer splits. It only needs normal data to train, which makes it useful for catching attacks the system has never seen before. We use it on both the command features and the telemetry features.

An autoencoder is a neural network that learns to copy its input through a small middle layer. When it is trained only on normal data, it copies normal windows well and unusual windows badly, so a large copying error is a sign of an anomaly [9]. We use a small autoencoder on the telemetry features.

## 4.3 How this project is different

Most published work looks only at telemetry and only answers the question "is something wrong?". This project looks at telemetry and command traffic together, and tries to answer a second question: "is it a natural fault or an attack?". It also gives a risk score and a short written reason for every alert, so an operator can understand why the system raised it.

## References for this section

[2] and [4] are listed under Section 3.

[5] K. Hundman, V. Constantinou, C. Laporte, I. Colwell and T. Soderstrom, "Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding," in Proc. 24th ACM SIGKDD Int. Conf. on Knowledge Discovery and Data Mining, 2018, pp. 387-395.

[6] L. Breiman, "Random Forests," Machine Learning, vol. 45, no. 1, pp. 5-32, 2001.

[7] T. Chen and C. Guestrin, "XGBoost: A Scalable Tree Boosting System," in Proc. 22nd ACM SIGKDD Int. Conf. on Knowledge Discovery and Data Mining, 2016, pp. 785-794.

[8] F. T. Liu, K. M. Ting and Z.-H. Zhou, "Isolation Forest," in Proc. 8th IEEE Int. Conf. on Data Mining (ICDM), 2008, pp. 413-422.

[9] M. Sakurada and T. Yairi, "Anomaly Detection Using Autoencoders with Nonlinear Dimensionality Reduction," in Proc. 2nd Workshop on Machine Learning for Sensory Data Analysis (MLSDA), 2014, pp. 4-11.


# 5. Methodology: Command Models and Baseline

This part describes the command side of the system and the fixed-threshold baseline. The data, simulator and digital twin are described by Usman, and the telemetry models and fusion are described by Haris.

## 5.1 Command features

The simulator writes one row for every command sent to the satellite. Each row has the time, the command type, a sequence number, the source of the command, and whether the satellite was in contact with a ground station at that moment (the ground pass). Like the rest of the system, the command side works on 5-minute windows. For each window we calculate the following eight features from the commands inside it:

1. Command count: how many commands were sent in the window. A flooding attack sends many more commands than normal.
2. Mean time between commands, and
3. Shortest time between commands: during flooding, commands arrive very close together.
4. Repeated sequence numbers: how many commands use a sequence number that was already used earlier in the log. Normal commands count up, so a repeated number is a strong sign of a replay attack.
5. Mean sequence number jump: the average difference between one sequence number and the next. In normal traffic this is about 1. Replayed or forged commands cause large jumps.
6. Fraction outside the ground pass: the share of commands sent when no ground station should be in contact with the satellite.
7. Unknown source count: how many commands came from a source that is not a known ground station.
8. Command type entropy: how mixed the command types are. Unusual traffic can have an unusual mix of types.

All features use only the current window and earlier commands, never later ones, so the system could calculate them in real time. A window with no commands gets zero for every feature, except the two time-between-commands features. These are set to the full window length (300 seconds) instead of zero, because a gap of zero would look like flooding.

## 5.2 Supervised models for known attacks

For the supervised models, each window is given one of three targets: flooding, replay, or other. The other group contains normal windows, natural faults and false-data injection, because these do not change the command traffic in the same way.

We train two models on the training set and compare them:

1. Random Forest with 300 trees. Class weights are balanced so that the rare attack windows are not ignored.
2. XGBoost with 300 trees, a maximum depth of 4 and a learning rate of 0.1. Balanced sample weights are used for the same reason.

Both models use the same random seed (42) so the results can be repeated. They are compared on the validation set using precision, recall and F1 score for the flooding and replay classes, and the model with the higher average F1 is kept. The kept model gives two outputs for every window: the probability of flooding (p_flood) and the probability of replay (p_replay).

## 5.3 Isolation Forest for unseen attacks

A supervised model can only recognise attacks it has seen during training. To catch new kinds of attacks, we also train an Isolation Forest with 300 trees. It is trained only on windows labelled normal or natural fault, so it learns what normal command traffic looks like. When a window does not fit this pattern, it gets a high anomaly score (if_score_cmd). We flip the sign of the score from scikit-learn so that a higher score always means more unusual.

To test this, the project has a second experiment called "unseen". Here the training data contains no replay attacks at all, so the supervised model cannot learn them and p_replay is set to zero. Replay attacks in the test set must then be caught by the Isolation Forest score.

## 5.4 Fixed-threshold baseline

To show whether machine learning actually helps, we compare the full system with a simple rule that does not use any learning. A window raises an alarm if either of these is true:

1. Any raw telemetry channel, at any time step in the window, is more than 3 standard deviations away from its normal average.
2. The number of commands in the window is higher than the 99th percentile of command counts in normal windows.

The averages, standard deviations and command limit are all calculated from the training set only. On our data, the command limit came out as 8 commands per window.

This rule has a clear weakness. Satellite readings rise and fall naturally during each orbit, which makes the standard deviation large. As a result, many small faults stay inside the normal range and are missed. The digital twin avoids this by predicting what each reading should be at that point in the orbit.

## 5.5 Avoiding data leakage

All command models and the baseline learn only from the training set. The validation set is used only to compare Random Forest with XGBoost. All results in the report come from the test sets, which the models never see during training. The outputs of the command side are saved as one file per dataset, with the columns window_id, p_flood, p_replay and if_score_cmd. These files are then used by the fusion model.

## 5.6 Results of the command models

Table A shows how Random Forest and XGBoost did on the validation set for the two command attacks. These numbers were used only to choose the model. The final results of the full system on the test sets are reported in Section 7.

Table A. Command models on the validation set (main experiment)

| Model | Flooding F1 | Replay F1 | Average F1 |
|---|---|---|---|
| Random Forest | 1.000 | 0.938 | 0.969 |
| XGBoost | 1.000 | 0.909 | 0.955 |

In the main experiment, both models found every flooding window. Random Forest was slightly better on replay, so it was kept. In the unseen experiment, where the training data has no replay attacks, only flooding could be compared. Here XGBoost found 15 of the 16 flooding windows (F1 0.968) and Random Forest found 14 (F1 0.933), so XGBoost was kept. The two models are close, and the better one depends on the data, which is why we compare them on the validation set instead of picking one in advance.

The most important result of the command side is in the unseen experiment. The models never saw a replay attack during training, but the Isolation Forest still gave replay windows a clearly higher score than normal windows. On the test_replay set, the average score was 0.706 for replay windows and 0.445 for normal windows. The AUC was 0.973, which means that if we pick one replay window and one normal window at random, the replay window gets the higher score about 97 percent of the time. This shows that the Isolation Forest can catch a new kind of attack that the supervised models would miss.

The fixed-threshold baseline did much worse. On the main test set it raised an alarm on only 34.4 percent of event windows, while also raising false alarms on 7.5 percent of normal windows. On the test_replay set it caught only 21.8 percent of replay windows. With noisier sensors, it raised more alarms, but most of the extra ones were false: on test_noise3 the false-alarm rate rose to 16.6 percent. This is because sensor noise crosses the fixed 3-standard-deviation limit even when nothing is wrong. These numbers are for the baseline only. The full comparison between the baseline and the complete system is in Section 7.

All of these results come from simulated data, so they are higher than what would be expected on a real satellite.
