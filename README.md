<h1 align="center">🌧️ Extreme Rainfall Risk Scoring System</h1>
<h3 align="center">Hybrid BiLSTM + XGBoost with SHAP Explainability</h3>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10-blue?style=for-the-badge&logo=python" />
  <img src="https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?style=for-the-badge&logo=pytorch" />
  <img src="https://img.shields.io/badge/XGBoost-2.0.3-green?style=for-the-badge" />
  <img src="https://img.shields.io/badge/SHAP-0.49.1-orange?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Target-IEEE%20Access-00629B?style=for-the-badge&logo=ieee" />
</p>

<p align="center">
  <a href="https://rainfall-prediction-rho.vercel.app"><img src="https://img.shields.io/badge/🌐_Live_Showcase-rainfall--prediction--rho.vercel.app-22c55e?style=for-the-badge" /></a>
</p>

<p align="center">
  <b>Study Area:</b> South India (Tamil Nadu & Kerala) &nbsp;|&nbsp;
  <b>Period:</b> 2000–2023 &nbsp;|&nbsp;
  <b>Data:</b> 52,596 real daily records
</p>

---

## 📌 Overview

This repository contains the complete implementation of an **IEEE Access research paper** on extreme rainfall risk assessment using machine learning. The system:

1. **Downloads real atmospheric data** from ERA5 reanalysis (Open-Meteo API) and NOAA ENSO indices
2. **Trains a Hybrid BiLSTM + XGBoost model** using a novel residual correction architecture
3. **Generates a Risk Score Index (RSI)** on a 0–100 scale for each day
4. **Identifies causative factors** using SHAP (SHapley Additive exPlanations) explainability
5. **Maps prevention strategies** to each risk level

> **Target Journal:** IEEE Access (Impact Factor: 3.4)
> **Paper Title:** *Extreme Rainfall Risk Scoring System using Machine Learning: Identifying Key Causative Factors and Prevention Strategies*

---

## 📊 Final Results

### Model Comparison Table

| Model | R² | RMSE | MAE | Accuracy | Precision | Recall | F1-Score | AUC-ROC |
|---|---|---|---|---|---|---|---|---|
| **Hybrid BiLSTM+XGBoost** | **0.2024** | **0.2264** | **0.0960** | **93.51%** | **0.618** | **0.158** | **0.252** | **0.865** |
| Standalone BiLSTM | 0.1977 | 0.2271 | 0.0976 | 93.61% | 0.675 | 0.145 | 0.238 | 0.866 |
| Standalone XGBoost | 0.1935 | 0.2277 | 0.0968 | 93.51% | 0.729 | 0.096 | 0.169 | 0.863 |
| Random Forest | 0.1924 | 0.2278 | 0.0969 | 93.52% | 0.626 | 0.154 | 0.247 | 0.864 |

> 📝 **Note:** All metrics are evaluated under strict causal constraints — the model only uses data from day `t-1` (and earlier) to predict risk on day `t`, preventing any data leakage. The dataset is highly imbalanced (~95% normal days, ~5% extreme events), making AUC-ROC of **0.865** the primary performance metric.

### Training Progress (BiLSTM — Hybrid Model)

| Epoch | Train Loss | Val Loss | Train MAE | Val MAE |
|-------|-----------|----------|-----------|---------|
| 1 | 0.0363 | 0.0419 | 0.0750 | 0.0811 |
| 5 | 0.0326 | 0.0407 | 0.0673 | 0.0928 |
| 10 | 0.0323 | 0.0404 | 0.0664 | 0.0834 |
| 15 | 0.0321 | 0.0402 | 0.0660 | 0.0820 |
| 20 | 0.0320 | 0.0401 | 0.0657 | 0.0815 |
| *Early Stop* | — | — | — | — |

> BiLSTM used **Early Stopping** (patience=15) and **ReduceLROnPlateau** (factor=0.5, patience=5, min_lr=1e-6). XGBoost residual corrector converged at ~160 boosting rounds (val RMSE: 0.04960).

### Risk Score Distribution (Test Set — 7,704 Days)

| Risk Level | RSI Range | Days | Percentage |
|------------|-----------|------|------------|
| 🟢 Low | 0–25 | 6,867 | 89.1% |
| 🟡 Moderate | 26–50 | 604 | 7.8% |
| 🟠 High | 51–75 | 182 | 2.4% |
| 🔴 Critical | 76–100 | 51 | 0.7% |

---

## 🧠 SHAP Causative Factor Rankings

Top 10 features driving extreme rainfall risk (by mean absolute SHAP value):

| Rank | Feature | Mean SHAP | Physical Meaning | Prevention Relevance |
|------|---------|-----------|------------------|---------------------|
| 🥇 1 | `rainfall_mm` | 0.00487 | Direct precipitation intensity | **High** |
| 🥈 2 | `rain_3day` | 0.00449 | Soil saturation from antecedent rainfall | **High** |
| 🥉 3 | `relative_humidity` | 0.00438 | Atmospheric moisture availability | Medium |
| 4 | `surface_pressure` | 0.00378 | Low pressure indicating storm development | Medium |
| 5 | `dewpoint_temp` | 0.00235 | Atmospheric moisture content indicator | Medium |
| 6 | `wind_speed` | 0.00204 | Moisture transport mechanism | Medium |
| 7 | `soil_moisture` | 0.00194 | Ground water absorption capacity | **High** |
| 8 | `rain_7day` | 0.00150 | Extended wet period — sustained moisture | **High** |
| 9 | `sst_anomaly` | 0.00109 | Sea surface temperature driving cyclonic activity | Medium |
| 10 | `enso_oni` | 0.00021 | Large-scale ENSO climate forcing | Low |

---

## 📁 Project Structure

```
Rainfall-prediction/
│
├── 📄 main.py                  # End-to-end 8-step pipeline orchestrator
├── 📄 config.py                # Central configuration (paths, hyperparameters, stations)
├── 📄 preprocessing.py         # Feature engineering + 30-day sliding window sequences
├── 📄 evaluation.py            # All metrics: R², RMSE, MAE, NSE, F1, AUC-ROC
├── 📄 risk_scoring.py          # RSI (0–100) computation + prevention strategies
├── 📄 explainability.py        # SHAP (TreeSHAP) analysis and visualizations
├── 📄 visualizations.py        # 11 publication-quality IEEE figures
├── 📄 requirements.txt         # Python dependencies
│
├── 📂 data/
│   ├── download_data.py        # Downloads ERA5 (Open-Meteo) + NOAA ONI data
│   └── raw/                    # Downloaded CSVs (auto-generated, gitignored)
│
├── 📂 models/
│   ├── bilstm_model.py         # PyTorch BiLSTM (2× Bidirectional LSTM + Dense)
│   ├── xgboost_residual.py     # XGBoost residual correction model
│   └── hybrid_model.py         # Hybrid fusion: BiLSTM prediction + XGBoost correction
│
└── 📂 results/
    ├── figures/                # All generated plots (gitignored — reproduced by running main.py)
    ├── models/                 # Saved model weights (gitignored)
    └── tables/                 # model_comparison.csv, shap_rankings.csv, rsi_results.csv
```

---

## 🏗️ Model Architecture

```
┌─────────────────────────────────────────────────────────┐
│              INPUT: 30-day Weather Window               │
│   (rainfall, humidity, pressure, wind, soil, ENSO ...)  │
└───────────────────┬─────────────────────────────────────┘
                    │
        ┌───────────▼────────────┐
        │   Bidirectional LSTM   │  128 units × 2 directions
        │       Layer 1          │  → 256 features
        │   + Dropout (0.3)      │
        └───────────┬────────────┘
                    │
        ┌───────────▼────────────┐
        │   Bidirectional LSTM   │  64 units × 2 directions
        │       Layer 2          │  → 128 features
        │   + Dropout (0.3)      │
        └───────────┬────────────┘
                    │
        ┌───────────▼────────────┐
        │  Dense(32, ReLU)       │
        │  Dense(1)              │  → BiLSTM Prediction (ŷ)
        └───────────┬────────────┘
                    │
          Residual = Actual − ŷ
                    │
        ┌───────────▼────────────┐
        │   XGBoost Regressor    │  Predicts residual (ê)
        │  (Tabular Day t-1      │  n_estimators=500
        │   atmospheric data)    │  max_depth=6, lr=0.05
        └───────────┬────────────┘
                    │
    ┌───────────────▼───────────────┐
    │  Final = ŷ_BiLSTM + ê_XGBoost │  → Risk Score Index (RSI)
    └───────────────────────────────┘
```

**Final Equation:**
```
y_final = ŷ_BiLSTM + ê_XGBoost
RSI = normalize(y_final) × 100  →  Risk Level (Low / Moderate / High / Critical)
```

---

## 🌍 Dataset Details

### Data Sources (100% Real Data — No Synthetic Data)

| Source | Description | API / URL |
|--------|-------------|-----------|
| **ERA5 Reanalysis** | Daily atmospheric variables 2000–2023 | [Open-Meteo Historical API](https://archive-api.open-meteo.com/v1/archive) |
| **NOAA ONI Index** | Oceanic Niño Index (ENSO) | [NOAA CPC](https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt) |

### Study Area: 6 Stations in South India

| Station | Latitude | Longitude | State |
|---------|----------|-----------|-------|
| Chennai | 13.08°N | 80.27°E | Tamil Nadu |
| Thiruvananthapuram | 8.52°N | 76.94°E | Kerala |
| Kochi | 9.97°N | 76.27°E | Kerala |
| Madurai | 9.92°N | 78.12°E | Tamil Nadu |
| Kozhikode | 11.25°N | 75.77°E | Kerala |
| Coimbatore | 11.0°N | 76.96°E | Tamil Nadu |

### Dataset Statistics

| Metric | Value |
|--------|-------|
| **Total records** | 52,596 daily samples |
| **Date range** | 2000-01-01 to 2023-12-31 |
| **Variables** | 10 engineered features |
| **Training samples** | 36,612 (70%) |
| **Validation samples** | 7,704 (15%) |
| **Test samples** | 7,704 (15%) |
| **Extreme event rate** | 4.99% (highly imbalanced) |
| **Missing values** | **Zero** |

### Features / Variables

| Feature | Source | Engineering |
|---------|--------|-------------|
| `rainfall_mm` | ERA5 `precipitation_sum` | Raw |
| `rain_3day` | ERA5 | 3-day rolling sum per station |
| `rain_7day` | ERA5 | 7-day rolling sum per station |
| `relative_humidity` | ERA5 `relative_humidity_2m_mean` | Raw |
| `surface_pressure` | ERA5 `surface_pressure_mean` | Raw |
| `wind_speed` | ERA5 `windspeed_10m_max` | km/h → m/s |
| `dewpoint_temp` | ERA5 `dewpoint_2m_mean` | Raw |
| `soil_moisture` | ERA5 `soil_moisture_0_to_7cm_mean` | Raw |
| `sst_anomaly` | NOAA ONI | ONI as Bay of Bengal SST proxy |
| `enso_oni` | NOAA ONI | Monthly value broadcast to daily |

---

## 🚀 How to Run

### 1. Clone the Repository
```bash
git clone https://github.com/anshumanvatsa/Rainfall-prediction.git
cd Rainfall-prediction
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
# PyTorch CPU (no GPU required):
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### 3. Run the Full Pipeline
```bash
python main.py
```

This will automatically:
- ✅ Download real ERA5 + NOAA data (~2 minutes)
- ✅ Preprocess and engineer 10 features
- ✅ Train Hybrid BiLSTM + XGBoost (~20–30 min on CPU)
- ✅ Train baseline models (BiLSTM, XGBoost, Random Forest)
- ✅ Compute RSI for all test days
- ✅ Run SHAP explainability
- ✅ Generate 11 publication-quality figures
- ✅ Save all result tables to `results/tables/`

### 4. Download Data Only (Optional)
```bash
python data/download_data.py
```

---

## 📈 Generated Figures

All figures are saved to `results/figures/` and are publication-ready (300 DPI, IEEE format):

| Figure | Description |
|--------|-------------|
| `training_history.png` | BiLSTM loss curves (train vs validation) |
| `roc_comparison.png` | ROC curves for all 4 models |
| `confusion_matrix_*.png` | Confusion matrix for Hybrid model |
| `actual_vs_predicted_*.png` | Scatter plot of predictions vs ground truth |
| `shap_summary.png` | SHAP bar chart — global feature importance |
| `shap_beeswarm.png` | SHAP beeswarm — per-sample impact distribution |
| `shap_force_33.png` | SHAP force plot — individual event explanation |
| `rsi_timeseries.png` | Risk Score Index over time |
| `risk_distribution_pie.png` | Risk level breakdown (Low/Moderate/High/Critical) |
| `model_comparison_bar.png` | Performance comparison bar chart |
| `feature_correlation.png` | Pearson correlation heatmap |

---

## ⚙️ Hyperparameters

### BiLSTM (PyTorch)
| Parameter | Value |
|-----------|-------|
| Architecture | BiLSTM → BiLSTM → Dense(32) → Dense(1) |
| Layer 1 units | 128 (×2 directions = 256 output) |
| Layer 2 units | 64 (×2 directions = 128 output) |
| Dropout | 0.3 |
| Optimizer | Adam (lr=0.001) |
| Loss | MSE |
| Batch size | 64 |
| Max epochs | 100 |
| Early stopping | patience=15 |
| LR scheduler | ReduceLROnPlateau (factor=0.5, patience=5) |
| Lookback window | 30 days |
| Random seed | 42 |

### XGBoost Residual Corrector
| Parameter | Value |
|-----------|-------|
| n_estimators | 500 |
| max_depth | 6 |
| learning_rate | 0.05 |
| subsample | 0.8 |
| colsample_bytree | 0.8 |
| early_stopping_rounds | 20 |
| eval_metric | RMSE |

---

## 🛡️ Risk Score Index (RSI) & Prevention Strategies

| RSI | Risk Level | Color | Prevention Strategy |
|-----|------------|-------|---------------------|
| 0–25 | **Low** | 🟢 | Routine monitoring of weather forecasts |
| 26–50 | **Moderate** | 🟡 | Alert local authorities; standby emergency readiness |
| 51–75 | **High** | 🟠 | Mobilize emergency teams; issue public flood warnings |
| 76–100 | **Critical** | 🔴 | Mandatory evacuation; immediate emergency deployment |

---

## 📦 Requirements

```
torch>=2.5.1
xgboost==2.0.3
scikit-learn==1.5.0
shap==0.49.1
pandas==2.2.2
numpy==1.26.4
scipy==1.15.3
matplotlib==3.9.0
seaborn==0.13.2
requests==2.32.2
imbalanced-learn==0.14.2
joblib
tqdm
```

---

## 📚 Paper Reference

> **[Manuscript under preparation for IEEE Access]**
> *"Extreme Rainfall Risk Scoring System using Machine Learning: Identifying Key Causative Factors and Prevention Strategies"*
> Study Area: South India (Tamil Nadu & Kerala), 2000–2023

---

## 📝 License

This project is licensed under the MIT License.

---

<p align="center">Made with ❤️ for IEEE Access Publication | Data: ERA5 + NOAA (Open Access)</p>
