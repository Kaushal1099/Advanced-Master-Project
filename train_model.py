import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

DATA_FILE = "clean_SelectedFeatures-10s-TOR-NonTOR.csv"
LABEL_COL = "label"

# 1. Load data
df = pd.read_csv(DATA_FILE)
print("Data shape:", df.shape)
print(df[LABEL_COL].value_counts())

# 2. Split X, y
X = df.drop(columns=[LABEL_COL])
y = df[LABEL_COL]

# ========= FIX: Replace inf and NaN =========
print("\nChecking for inf/nan values...")
print("Inf values:", np.isinf(X).sum().sum())
print("NaN values:", np.isnan(X).sum().sum())

# Replace inf with NaN, then fill NaN with 0 (or median)
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(0)  # or use X.fillna(X.median())

print("After fixing - Inf:", np.isinf(X).sum().sum())
print("After fixing - NaN:", np.isnan(X).sum().sum())
# ============================================

# 3. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

print("\nTrain size:", X_train.shape[0])
print("Test size :", X_test.shape[0])

# 4. Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. Train RF
rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train_scaled, y_train)

# 6. Evaluate
y_pred = rf.predict(X_test_scaled)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("\n=== Random Forest Performance ===")
print(f"Accuracy : {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall   : {rec:.4f}")
print(f"F1-score : {f1:.4f}")
print("\nConfusion matrix:")
print(cm)

# 7. Save model + scaler
os.makedirs("models", exist_ok=True)

with open("models/random_forest_model.pkl", "wb") as f:
    pickle.dump(rf, f)

with open("models/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("\n✓ Model and scaler saved to 'models/'")

# 8. Top features
importances = rf.feature_importances_
feature_names = X.columns
sorted_idx = np.argsort(importances)[::-1][:10]

print("\nTop 10 important features:")
for idx in sorted_idx:
    print(f"  {feature_names[idx]}: {importances[idx]:.4f}")

print("\nDone! ✓")
