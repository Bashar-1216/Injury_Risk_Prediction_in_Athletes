# Injury Risk Prediction in Athletes ⚽

## Project Description

This project develops an end-to-end Machine Learning system to predict injury risk in athletes using multimodal physiological, biomechanical, and training data. The solution achieves **99%+ accuracy** with high recall, making it suitable for deployment in sports medicine contexts where minimizing false negatives (missed injuries) is critical.

**Key Features:**

- Comprehensive data quality analysis (5 dimensions: Completeness, Uniqueness, Validity, Consistency, Timeliness)
- Advanced feature engineering (6 derived physiological indicators)
- Production-ready sklearn Pipeline with automated preprocessing
- Statistical validation (Mann-Whitney U & Kolmogorov-Smirnov tests, p < 0.05)
- Interactive Streamlit dashboard for real-time risk assessment

---

## How to Run the Code

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Jupyter Notebook (Full Analysis)

```bash
jupyter notebook Injury_Risk_Prediction_Full_Analysis.ipynb
```

**OR** using JupyterLab:

```bash
jupyter lab
# Navigate to: Injury_Risk_Prediction_Full_Analysis.ipynb
```

### 3. Run the Interactive Dashboard (Optional)

```bash
streamlit run app_pro.py
```

The dashboard will open at `http://localhost:8501`

---

## Dataset Source

- **Name:** Sports Multimodal Data
- **Source:** Kaggle
- **Description:** Public dataset containing comprehensive athlete metrics including:

  - **Physiological:** Heart Rate, SpO2, Blood Pressure, Skin Temperature
  - **Biomechanical:** Impact Force, Jump Height, Gait Symmetry, Range of Motion
  - **Training:** Duration, Intensity, Rest Period, Repetition Count
  - **History:** Previous Injuries, Fatigue Index

- **Target Variable:** `injury_risk` (Binary: 0 = Low Risk, 1 = High Risk)
- **Challenge:** Class imbalance (~95% Low Risk, ~5% High Risk)

---

## Folder Structure

```
fi/
├── data/
│   ├── raw/
│   │   └── sports_multimodal_data.csv          # Original dataset
│   └── processed/
│       └── sports_injury_cleaned_final.csv     # Cleaned data (Phase 2 output)
│
├──Injury_Risk_Prediction_Full_Analysis.ipynb  # Complete analysis (12 phases)
│
├── models/
│   └── best_injury_risk_model.pkl              # Trained Pipeline (Feature Eng + Model)
│
├── figures/
│   ├── 01_target_dist.png                      # Target distribution
│   ├── 03_distributions.png                    # Feature distributions
│   ├── 03_correlation.png                      # Correlation heatmap
│   ├── 06_preprocessing_effect.png             # Before/After preprocessing
│   └── 09_confusion_matrix.png                 # Model evaluation
├── app_pro.py                                   # Streamlit dashboard for predictions
├── requirements.txt                             # Python dependencies
├── README.md                                    # This file
```

---
