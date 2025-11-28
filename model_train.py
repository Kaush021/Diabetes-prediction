import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    roc_auc_score, RocCurveDisplay
)
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create outputs directory
os.makedirs("outputs", exist_ok=True)

# Load dataset
data = pd.read_csv("diabetes.csv")  # Place dataset in same folder

X = data.drop("Outcome", axis=1)
y = data["Outcome"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Hyperparameter tuning
params = {
    "n_estimators": [100, 150, 200],
    "max_depth": [None, 5, 10],
}
grid = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid=params,
    cv=3,
    scoring="roc_auc",
    n_jobs=-1
)
grid.fit(X_train_scaled, y_train)
model = grid.best_estimator_

print("Best Hyperparameters:", grid.best_params_)

# Predictions
y_pred = model.predict(X_test_scaled)

# Evaluation
acc = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, model.predict_proba(X_test_scaled)[:, 1])
print("\nAccuracy:", acc)
print("ROC-AUC:", auc)
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ROC Plot
plt.figure(figsize=(6,5))
RocCurveDisplay.from_estimator(model, X_test_scaled, y_test)
plt.title("ROC Curve - Diabetes Prediction")
plt.savefig("outputs/roc_curve.png")
plt.close()

# Feature Importance Plot
importances = model.feature_importances_
features = X.columns

plt.figure(figsize=(8,5))
sns.barplot(x=importances, y=features)
plt.title("Feature Importance")
plt.tight_layout()
plt.savefig("outputs/feature_importance.png")
plt.close()

# Save model + scaler
joblib.dump(model, "diabetes_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\nSaved items in folder: outputs/")