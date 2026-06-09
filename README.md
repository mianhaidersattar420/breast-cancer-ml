# 🧬 Breast Cancer Classification — Machine Learning Project

A complete machine learning pipeline for classifying breast tumors as **malignant** or **benign** using the Breast Cancer Wisconsin (Diagnostic) Dataset.

---

## 📌 Project Overview

| Field | Detail |
|---|---|
| **Course** | Machine Learning (AING) |
| **Instructor** | Ms. Sana Younas |
| **Institution** | NFC Institute of Engineering & Technology |
| **Dataset** | Breast Cancer Wisconsin (Diagnostic) — `sklearn.datasets` |
| **Task Type** | Binary Classification + Regression Demo |

---

## 📂 Project Structure

```
breast-cancer-ml/
│
├── breast_cancer_ml.py        # Main Python script (full pipeline)
├── requirements.txt           # Dependencies
└── README.md                  # This file
```

---

## 🗂️ Dataset Description

- **Source:** Scikit-learn (originally UCI ML Repository)
- **Rows:** 569 samples
- **Features:** 30 numerical features (e.g., mean radius, mean texture, mean perimeter, mean area, mean smoothness, etc.)
- **Target:** Binary — `0` = Malignant, `1` = Benign
- **Data Type:** Float (all numerical, no missing values)

---

## ⚙️ Pipeline Steps

### 1. Data Loading & Exploration
- Loaded dataset from `sklearn.datasets.load_breast_cancer()`
- Inspected shape, feature names, class distribution

### 2. Data Preprocessing
- ✅ Checked for missing values → None found
- ✅ Target already encoded as `0` and `1`
- ✅ Applied `StandardScaler` for feature normalization
- ✅ 80/20 train-test split (`random_state=42`)
  - Train: 455 samples | Test: 114 samples

### 3. Data Visualization
- Histogram: Distribution of `mean radius` with KDE
- Scatter Plot: `mean radius` vs `mean texture` colored by class

### 4. Model Training
Three algorithms were trained:

| Model | Type | Library |
|---|---|---|
| Gaussian Naïve Bayes | Classification | `sklearn.naive_bayes` |
| Decision Tree | Classification | `sklearn.tree` |
| Linear Regression | Regression (demo) | `sklearn.linear_model` |

> Linear Regression was used to predict `mean area` from other features (as a regression demonstration).

### 5. Model Evaluation

| Model | Metric | Score |
|---|---|---|
| **Naïve Bayes** | Accuracy | **0.9649** |
| **Decision Tree** | Accuracy | 0.9474 |
| **Linear Regression** | R² Score | 0.9958 |
| **Linear Regression** | RMSE | 21.9101 |

---

## 📊 Results & Conclusion

- **Naïve Bayes** achieved the highest classification accuracy (~96.49%), showing the Gaussian and conditional independence assumptions hold well for this dataset.
- **Decision Tree** performed solidly at ~94.74% but is more prone to overfitting without tuning.
- **Linear Regression** captured the relationship between `mean area` and other features extremely well (R² ≈ 0.996).

---

## 🚀 How to Run

```bash
# 1. Clone or download the project
cd breast-cancer-ml

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the pipeline
python breast_cancer_ml.py
```

---

## 📦 Requirements

```
scikit-learn
pandas
numpy
matplotlib
seaborn
```

---

## 📚 References

- [UCI ML Repository — Breast Cancer Wisconsin Dataset](https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+(Diagnostic))
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- Street, W.N., Wolberg, W.H., Mangasarian, O.L. (1993). *Nuclear feature extraction for breast tumor diagnosis.*
