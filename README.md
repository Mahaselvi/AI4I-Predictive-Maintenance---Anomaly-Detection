# Anomaly Detection on Machine Sensor Data (AI4I 2020)
 
Can failing machine runs be spotted from sensor readings alone, without telling the algorithm which runs failed? This project compares five unsupervised detectors on a predictive maintenance dataset, scores them against the real failure labels, and measures how expensive each one is to run (speed and model size), which matters for small edge devices.
 
## Dataset
 
**AI4I 2020 Predictive Maintenance Dataset** (S. Matzka, 2020), UCI Machine Learning Repository, [doi:10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C), licensed CC BY 4.0.
 
- Synthetic data modelled on a milling machine: 10,000 runs.
- **339 failures (3.39%)**, so failures are rare, as in real maintenance data.
- Six input features: `Type` (product quality L/M/H, encoded as 0/1/2), air temperature, process temperature, rotational speed, torque and tool wear.
- Failures come from five failure modes: heat dissipation, power failure and overstrain (rules on the readings), tool wear (random failure after about 200 to 240 minutes of wear), and purely random failures (0.1%).
 
Loaded with `ucimlrepo` (`fetch_ucirepo(id=601)`).
 
**No label leakage:** the failure-mode columns (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) give the answer away, so they were dropped along with the ID columns. `Machine failure` is used only to evaluate the detectors, never to train them.
 
## Exploration
 
![Distributions of normal and failed runs](Histplot.png)
 
Failed runs tend to have lower rotational speed (a peak near 1,300 to 1,400 rpm, plus a small group at very high speed), higher torque (a peak around 50 to 70 Nm, plus a small group at very low torque), and tool wear concentrated near 200 to 220 minutes. These patterns agree with the dataset's documented failure rules.
 
## Detectors
 
All features were standardised first. Each method gives every run an **anomaly score** (higher means more unusual). None of them sees the labels.
 
| Method | Idea | Settings |
|---|---|---|
| K-means distance | distance to the nearest centroid | k=3 |
| DBSCAN noise | points not in any dense region (label -1) | eps=1.07 (97th percentile of the 10th-neighbour distance), min_samples=10 |
| Isolation Forest | anomalies are isolated with fewer random splits | 200 trees |
| One-Class SVM | learns a boundary around the data | RBF kernel, nu=0.05 |
| PCA reconstruction error | compress to 3 components and rebuild; poorly rebuilt rows are unusual | 3 components |
 
**Choosing k for K-means.**
 
![Elbow and silhouette plots](kmeans_elbow_silhouette.png)
 
The WCSS curve falls smoothly with no sharp elbow. The silhouette score is highest at k=2 (about 0.215) and almost as high at k=3 (about 0.214), then drops to about 0.183 by k=6. All silhouette values are low (under 0.22), which means the data forms one continuous cloud and not well-separated groups. k=3 was chosen as the largest k that keeps the silhouette near its maximum.
 
## Results
 
Detection quality, measured against `Machine failure`. For the ranking metrics (ROC-AUC, average precision) the full score is used. For precision, recall and F1, the top 3.39% most anomalous rows are flagged (the true failure rate), except DBSCAN, which flags its noise points.
 
| Method | ROC-AUC | Avg. precision | Precision | Recall | F1 | Rows flagged |
|---|---|---|---|---|---|---|
| One-Class SVM | **0.771** | **0.208** | **0.265** | **0.265** | **0.265** | 339 |
| K-means distance | 0.769 | 0.191 | 0.215 | 0.215 | 0.215 | 339 |
| Isolation Forest | 0.763 | 0.121 | 0.153 | 0.153 | 0.153 | 339 |
| PCA reconstruction | 0.660 | 0.084 | 0.130 | 0.130 | 0.130 | 339 |
| DBSCAN noise | 0.559 | 0.075 | 0.355 | 0.127 | 0.187 | 121 |
 
A random detector would score an average precision of 0.034 (the failure rate). Precision, recall and F1 are identical for four methods because each flags exactly 339 rows, the same as the number of real failures.
 
![ROC and precision-recall curves](roc_pr_curves.png)
 
Cost of each detector (measured on a laptop, not on a device):
 
| Method | µs per row (batch) | µs per row (one at a time) | Size on disk (KB) |
|---|---|---|---|
| K-means distance | 0.6 | 1,036.7 | 39.9 |
| One-Class SVM | 64.1 | 318.5 | 36.0 |
| PCA reconstruction | 0.2 | 206.0 | 1.2 |
| Isolation Forest | 33.9 | 28,530.0 | 2,743.0 |
 
DBSCAN is left out of this table because it cannot score a new point without being run again on the data.
 
## Findings
 
- **All detectors beat random, but only moderately.** The best ones flag rows that are real failures about 21% to 27% of the time, roughly 6 to 8 times the 3.4% base rate, and they still miss about three quarters of the failures.
- **One-Class SVM and K-means distance are the best at detecting.** Their ROC-AUC values (0.771 and 0.769) are almost the same, and the One-Class SVM is slightly ahead on average precision.
- **K-means gives nearly the same detection at a fraction of the compute.** In batch it takes 0.6 µs per row against 64.1 µs for One-Class SVM, about 100 times less, and its model is tiny: only 3 centroids of 6 numbers each (18 values). The saved file is larger (39.9 KB) because of the scikit-learn wrapper around those numbers.
- **Isolation Forest is the most expensive and not the most accurate.** It takes about 2.7 MB on disk, which is roughly 70 times the K-means file, and is the slowest to score. Its detection quality (ROC-AUC 0.763, average precision 0.121) is below both K-means and One-Class SVM here.
- **PCA reconstruction is the smallest model (1.2 KB) but the weaker detector** (ROC-AUC 0.660).
- **DBSCAN ranks worst but is the most precise on the points it flags.** Its 121 noise points are 35.5% real failures, but it finds only 12.7% of all failures, and it cannot score new readings.
- **Detection is limited by the data itself.** Some failures in this dataset are random, with nothing in the sensor readings that gives them away, so no detector can reach perfect recall.
 
## Limitations
 
- The data is synthetic, so real machines may behave differently.
- The detection threshold used the true failure rate (flagging the top 3.39%). In practice this number isn't known in advance.
- Settings were chosen with simple rules (k=3, nu=0.05, 3 PCA components, eps from a percentile) and were not tuned, so the ranking could change with tuning.
- Timings come from a laptop. The one-row timings are dominated by library overhead and should not be read as device speed. The claim that K-means is cheap for a small device comes from counting its stored values and operations, and it was not measured on hardware.
- One dataset and one random seed were used.
- Recall per failure mode (which kinds of failure each detector catches) was not analysed.
 
## Ideas to extend
 
- Recall per failure mode, using the mode columns for evaluation only.
- Tune each detector's settings and compare.
- Train the One-Class SVM only on normal runs and compare.
- Repeat on a dataset with raw sensor signals, such as bearing vibration or motion-sensor data.
- Port the K-means scoring step (3 centroids and a threshold) to a microcontroller.
 
## Project structure
 
```
anomaly-detection/
├── Anomaly_Detection.ipynb
├── Histplot.png
├── kmeans_elbow_silhouette.png
├── roc_pr_curves.png
└── README.md
```
 
## How to run
 
```bash
pip install numpy pandas matplotlib scikit-learn joblib ucimlrepo jupyter
jupyter notebook Anomaly_Detection.ipynb
```
 
The dataset is downloaded automatically by `ucimlrepo` (internet access needed).
 
## What I learned
 
- How to evaluate an unsupervised detector against labels with ROC-AUC, average precision, precision and recall, and why accuracy is misleading when failures are only 3.4% of the data.
- How five different ideas (distance, density, isolation, boundary and reconstruction) turn into anomaly scores.
- Why the cheapest detector can be the better choice on a small device, and how to measure model size and speed.
- To check carefully for label leakage and for silent bugs (a misspelled model name made one timing meaningless until I caught it).
 