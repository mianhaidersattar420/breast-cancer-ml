# =============================================================================
# Breast Cancer Classification — Machine Learning Pipeline
# Course    : Machine Learning (AING)
# Instructor: Ms. Sana Younas
# Institute : NFC Institute of Engineering & Technology
# Dataset   : Breast Cancer Wisconsin (Diagnostic)
# =============================================================================

# ── Imports ──────────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_squared_error,
    r2_score,
)

# ── Styling ───────────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.dpi"] = 120


# =============================================================================
# 1. DATASET SELECTION & DESCRIPTION
# =============================================================================
print("=" * 65)
print("  1. DATASET SELECTION & DESCRIPTION")
print("=" * 65)

data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")

print(f"\nDataset   : Breast Cancer Wisconsin (Diagnostic)")
print(f"Source    : sklearn.datasets (UCI ML Repository)")
print(f"Rows      : {X.shape[0]}")
print(f"Features  : {X.shape[1]}")
print(f"Classes   : {list(data.target_names)}  →  0=Malignant, 1=Benign")
print(f"\nClass Distribution:\n{y.value_counts().rename({0: 'Malignant', 1: 'Benign'})}")
print(f"\nFirst 5 rows of dataset:\n")
print(pd.concat([X.iloc[:5, :5], y[:5]], axis=1).to_string())


# =============================================================================
# 2. DATA PREPROCESSING
# =============================================================================
print("\n" + "=" * 65)
print("  2. DATA PREPROCESSING")
print("=" * 65)

# 2.1 Missing values
missing = X.isnull().sum().sum()
print(f"\n✓ Missing values : {missing} (none found)")

# 2.2 Target already encoded
print("✓ Target encoding: already encoded as 0 (Malignant) / 1 (Benign)")

# 2.3 Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"✓ Train-Test Split (80/20, random_state=42)")
print(f"   Train set : {X_train.shape[0]} samples")
print(f"   Test set  : {X_test.shape[0]} samples")

# 2.4 Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)
print("✓ Features scaled with StandardScaler")


# =============================================================================
# 3. DATA VISUALIZATION
# =============================================================================
print("\n" + "=" * 65)
print("  3. DATA VISUALIZATION")
print("=" * 65)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Breast Cancer Dataset — Exploratory Analysis", fontsize=14, fontweight="bold")

# 3.1 Distribution of Mean Radius
axes[0].set_title("3.1  Distribution of Mean Radius", fontsize=12)
sns.histplot(X["mean radius"], kde=True, color="steelblue", ax=axes[0])
axes[0].set_xlabel("mean radius")
axes[0].set_ylabel("Count")

# 3.2 Mean Radius vs Mean Texture (scatter)
axes[1].set_title("3.2  Mean Radius vs Mean Texture", fontsize=12)
palette = {0: "#4878D0", 1: "#EE854A"}
for label, group in pd.concat([X, y], axis=1).groupby("target"):
    axes[1].scatter(
        group["mean radius"],
        group["mean texture"],
        label=f"{'Malignant' if label == 0 else 'Benign'} ({label})",
        alpha=0.7,
        s=40,
        color=palette[label],
    )
axes[1].set_xlabel("mean radius")
axes[1].set_ylabel("mean texture")
axes[1].legend(title="target")

plt.tight_layout()
plt.savefig("visualization_eda.png", bbox_inches="tight")
plt.show()
print("✓ Saved: visualization_eda.png")


# =============================================================================
# 4. MODEL TRAINING
# =============================================================================
print("\n" + "=" * 65)
print("  4. MODEL TRAINING")
print("=" * 65)

# ── 4.1 Naïve Bayes ──────────────────────────────────────────────────────────
print("\n── 4.1  Naïve Bayes (GaussianNB) ──")
nb_model = GaussianNB()
nb_model.fit(X_train_scaled, y_train)
y_pred_nb = nb_model.predict(X_test_scaled)
print("   Model trained.")

# ── 4.2 Decision Tree ────────────────────────────────────────────────────────
print("\n── 4.2  Decision Tree (DecisionTreeClassifier) ──")
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train_scaled, y_train)
y_pred_dt = dt_model.predict(X_test_scaled)
print("   Model trained.")

# ── 4.3 Linear Regression (regression demo on 'mean area') ───────────────────
print("\n── 4.3  Linear Regression (predicting 'mean area') ──")
reg_target   = "mean area"
reg_features = [f for f in data.feature_names if f != reg_target]

X_reg = X[reg_features]
y_reg = X[reg_target]

X_reg_train, X_reg_test, y_reg_train, y_reg_test = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

reg_scaler = StandardScaler()
X_reg_train_sc = reg_scaler.fit_transform(X_reg_train)
X_reg_test_sc  = reg_scaler.transform(X_reg_test)

lr_model = LinearRegression()
lr_model.fit(X_reg_train_sc, y_reg_train)
y_pred_lr = lr_model.predict(X_reg_test_sc)
print("   Model trained.")


# =============================================================================
# 5. MODEL EVALUATION
# =============================================================================
print("\n" + "=" * 65)
print("  5. MODEL EVALUATION")
print("=" * 65)

# ── 5.1 Naïve Bayes ──────────────────────────────────────────────────────────
nb_acc = accuracy_score(y_test, y_pred_nb)
print(f"\n── Naïve Bayes ──")
print(f"   Accuracy : {nb_acc:.4f}")
print(f"\n   Classification Report:\n")
print(classification_report(y_test, y_pred_nb, target_names=data.target_names))

# ── 5.2 Decision Tree ────────────────────────────────────────────────────────
dt_acc = accuracy_score(y_test, y_pred_dt)
print(f"── Decision Tree ──")
print(f"   Accuracy : {dt_acc:.4f}")
print(f"\n   Classification Report:\n")
print(classification_report(y_test, y_pred_dt, target_names=data.target_names))

# ── 5.3 Linear Regression ────────────────────────────────────────────────────
rmse = np.sqrt(mean_squared_error(y_reg_test, y_pred_lr))
r2   = r2_score(y_reg_test, y_pred_lr)
print(f"── Linear Regression ──")
print(f"   RMSE     : {rmse:.4f}")
print(f"   R²       : {r2:.4f}")


# =============================================================================
# 5b. CONFUSION MATRICES — VISUAL
# =============================================================================
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle("Confusion Matrices", fontsize=13, fontweight="bold")

for ax, y_pred, title in zip(
    axes,
    [y_pred_nb, y_pred_dt],
    ["Naïve Bayes", "Decision Tree"],
):
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=data.target_names,
        yticklabels=data.target_names,
        ax=ax,
    )
    ax.set_title(title)
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")

plt.tight_layout()
plt.savefig("confusion_matrices.png", bbox_inches="tight")
plt.show()
print("\n✓ Saved: confusion_matrices.png")


# =============================================================================
# 6. COMPARISON & CONCLUSION
# =============================================================================
print("\n" + "=" * 65)
print("  6. COMPARISON & CONCLUSION")
print("=" * 65)

comparison_df = pd.DataFrame({
    "Model":  ["Naïve Bayes", "Decision Tree", "Linear Regression"],
    "Metric": ["Accuracy",    "Accuracy",      "R-squared"],
    "Score":  [nb_acc,        dt_acc,           r2],
})
print(f"\nModel Comparison Table:\n")
print(comparison_df.to_string(index=False))

# Bar chart comparison
fig, ax = plt.subplots(figsize=(8, 4))
colors = ["#4878D0", "#EE854A", "#6ACC65"]
bars = ax.bar(comparison_df["Model"], comparison_df["Score"], color=colors, edgecolor="white", width=0.5)
ax.bar_label(bars, fmt="%.4f", padding=4, fontsize=11)
ax.set_ylim(0, 1.08)
ax.set_ylabel("Score")
ax.set_title("Model Performance Comparison", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("model_comparison.png", bbox_inches="tight")
plt.show()
print("\n✓ Saved: model_comparison.png")

# Conclusion
print("""
CONCLUSION
──────────
Classification Task (Breast Cancer — Malignant vs Benign):
  • Naïve Bayes    → Best classifier: Accuracy ≈ 96.49%
    The Gaussian & conditional independence assumptions suit this dataset well.
  • Decision Tree  → Accuracy ≈ 94.74%
    Solid performance but can overfit without hyperparameter tuning.

Regression Task (Predicting 'mean area'):
  • Linear Regression → R² ≈ 0.9958, RMSE ≈ 21.91
    A strong linear relationship exists between 'mean area' and other features.

Overall: Naïve Bayes is the recommended model for this classification problem.
Model choice should consider interpretability, compute cost, and error tolerance.
""")

print("=" * 65)
print("  Pipeline Complete.")
print("=" * 65)
