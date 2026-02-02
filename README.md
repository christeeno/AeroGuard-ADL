## 🛫 Project Overview
**AeroAnomaly** is a machine learning framework designed to identify and pinpoint anomalies in commercial aircraft sensor data. 

While traditional anomaly detection often provides a binary "normal/abnormal" label for an entire flight, this project focuses on **Anomaly Localization**. Our goal is to provide actionable intelligence by identifying:
1.  **Which** specific sensor(s) are deviating from expected behavior.
2.  **When** exactly the anomaly occurred within the flight timeline.

## 📊 Dataset: NASA DASHlink
This project utilizes the [NASA DASHlink](https://dashlink.arc.nasa.gov/) (Discovery in Aeronautics Systems Health) repository. We focus on Flight Data Recorder (FDR) telemetry, which includes:

* **High Dimensionality:** Over 180+ sensors (Altitude, Airspeed, Engine EGT, Flap positions, G-Force, etc.).
* **Temporal Context:** Sequential data captured at varying frequencies (1Hz to 16Hz).
* **Challenges:** Severe class imbalance and complex physical dependencies between sensors.



## 🛠 Key Features
* **Unsupervised Detection:** Utilizing **Convolutional Autoencoders (CAE)** and **LSTMs** to learn a "normal" flight profile without needing labeled anomaly data.
* **Anomaly Localization:** Implementing **Reconstruction Error Analysis** and **SHAP (SHapley Additive exPlanations)** to attribute anomalies to specific sensor features.
* **Sliding Window Processing:** Efficient handling of long-duration flight data using overlapping temporal windows.
* **Visual Analytics:** Interactive dashboards to overlay anomaly scores on 3D flight paths.

## 🏗 Project Architecture


1.  **Preprocessing:** Data cleaning, normalization, and handling of asynchronous sensor sampling rates.
2.  **Feature Engineering:** Extraction of rolling statistics and frequency-domain features.
3.  **Model Inference:** Calculation of the reconstruction loss or isolation score.
4.  **Localization Engine:** Decomposition of the error vector to identify the root-cause sensor.

## 💻 Tech Stack
* **Language:** Python
* **Data Handling:** `pandas`, `numpy`, `scipy` (for `.mat` file parsing)
* **Machine Learning:** `scikit-learn`, `TensorFlow` / `PyTorch`
* **Explainability:** `SHAP`
* **Visualization:** `Plotly`, `Matplotlib`

## 🚀 Getting Started

### Prerequisites
* Python 3.8 or higher
* NASA DASHlink account (to download raw data)

### Installation
```bash
git clone [https://github.com/christeeno/AeroAnomaly.git]
cd AeroAnomaly
pip install -r requirements.txt
