# 🤖 Automation Project ROI Prediction

**PhD Portfolio Project** — Machine Learning for Business Value Estimation  
*Regression · Feature Engineering · Gradient Boosting · Streamlit Dashboard*

---

## 📌 Overview

This project builds a full ML pipeline to **predict the ROI of industrial automation projects** using a dataset of 50,000 real-world deployments spanning 56 countries and 26 industries.

**Research Question:**
> *What project-level, organisational, and deployment characteristics most strongly predict the ROI of automation initiatives — and can we estimate ROI reliably at project inception?*

---

## 🔍 Key Features

| Component | Description |
|---|---|
| 🧹 `src/preprocessing.py` | Date parsing, 8 engineered ratio features, OHE pipeline |
| 🤖 `src/models.py` | Ridge · Random Forest · Gradient Boosting comparison via 5-fold CV |
| 📊 `src/visualize.py` | 7 reusable publication-quality plotting functions |
| 📓 `notebooks/roi_prediction.ipynb` | Full EDA → training → evaluation → prediction workflow |
| 🎛️ `src/dashboard.py` | Streamlit app with live ROI predictor, EDA tabs, project explorer |

---

## 📁 Project Structure

```
automation_roi_ml/
├── data/
│   └── automation_projects.csv       # 50,000 rows × 18 features
├── notebooks/
│   └── roi_prediction.ipynb          # Full analysis notebook
├── src/
│   ├── __init__.py
│   ├── preprocessing.py              # Feature engineering pipeline
│   ├── models.py                     # Model training & evaluation
│   ├── visualize.py                  # Plotting utilities
│   └── dashboard.py                  # Streamlit dashboard
├── models/                           # Saved model artifacts (auto-generated)
├── assets/                           # Exported figures & CSVs (auto-generated)
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone & install
```bash
git clone https://github.com/YOUR_USERNAME/automation-roi-prediction.git
cd automation-roi-prediction
pip install -r requirements.txt
```

### 2. Run the notebook
```bash
jupyter notebook notebooks/roi_prediction.ipynb
```

### 3. Launch the dashboard
```bash
streamlit run src/dashboard.py
```

---

## 📐 Feature Engineering

| Feature | Formula | Rationale |
|---|---|---|
| `savings_to_budget_ratio` | `annual_savings / budget` | Efficiency proxy |
| `savings_per_robot` | `annual_savings / robots_deployed` | Robot productivity |
| `budget_per_robot` | `budget / robots_deployed` | Investment intensity |
| `hours_saved_per_robot` | `hours_saved / robots_deployed` | Labour-displacement rate |
| `duration_days` | `completion − start` | Project velocity |
| `start_year/month/quarter` | parsed from `start_date` | Temporal trend capture |

---

## 🤖 Models Compared

| Model | Notes |
|---|---|
| **Ridge Regression** | Baseline linear model; fast, interpretable |
| **Random Forest** | Non-parametric ensemble; handles interactions |
| **Gradient Boosting** | Best performer; sequential residual correction |

All models evaluated with **5-fold cross-validation** on MAE, RMSE and R².

---

## 📊 Dashboard Tabs

| Tab | Content |
|---|---|
| 📊 EDA | ROI distribution, by automation type, industry heatmap, AI × cloud matrix |
| 🏆 Model Performance | Actual vs. predicted scatter, residual histogram |
| 🔑 Feature Importance | Interactive top-N importance bar chart |
| 🔍 Project Explorer | Filterable table with CSV export |

**Sidebar** includes a live ROI predictor: fill in project parameters → instant prediction.

---

## 📦 Requirements

```
pandas>=2.0
numpy>=1.24
matplotlib>=3.7
seaborn>=0.12
scikit-learn>=1.3
joblib>=1.3
streamlit>=1.30
jupyter>=1.0
```

---

## 📄 License

MIT License — free for academic and research use.

---

## 👤 Author

**[Your Name]**  
PhD Candidate, [Department · University · Year]

> *Part of a PhD portfolio demonstrating applied machine learning for business analytics.*
