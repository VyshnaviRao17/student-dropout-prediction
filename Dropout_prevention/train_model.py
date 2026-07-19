"""
train_model.py
==============
Loads both CSVs, performs feature-level integration, trains a
RandomForestClassifier and saves it as model.pkl.

Datasets
--------
- student_dropout_dataset_v3.csv  → academic + dropout label
- StudentPerformanceFactors.csv   → psychological / performance features
"""

import os
import pickle
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASETS_DIR = os.path.join(BASE_DIR, "datasets")

ACADEMIC_FILE = os.path.join(DATASETS_DIR, "student_dropout_dataset_v3.csv")
PSYCH_FILE    = os.path.join(DATASETS_DIR, "StudentPerformanceFactors.csv")
MODEL_PATH    = os.path.join(BASE_DIR, "model.pkl")

# ── Load datasets ──────────────────────────────────────────────────────────────
print("[1/6] Loading datasets …")
academic_df = pd.read_csv(ACADEMIC_FILE)
psych_df    = pd.read_csv(PSYCH_FILE)

print(f"      Academic  shape : {academic_df.shape}")
print(f"      Psych     shape : {psych_df.shape}")

# ── Select relevant columns ────────────────────────────────────────────────────
print("[2/6] Selecting relevant columns …")

# Academic dataset columns
acad_cols = ["Attendance_Rate", "GPA", "Study_Hours_per_Day",
             "Assignment_Delay_Days", "Stress_Index", "Dropout"]
academic_df = academic_df[acad_cols].copy()
academic_df.rename(columns={
    "Attendance_Rate":       "attendance",
    "GPA":                   "gpa",
    "Study_Hours_per_Day":   "study_hours",
    "Assignment_Delay_Days": "assignment_delay",
    "Stress_Index":          "stress_level",
    "Dropout":               "dropout",
}, inplace=True)

# Psychological / performance dataset columns
psych_cols = ["Sleep_Hours", "Motivation_Level", "Peer_Influence"]
psych_df = psych_df[psych_cols].copy()
psych_df.rename(columns={
    "Sleep_Hours":      "sleep_hours",
    "Motivation_Level": "motivation_level",
    "Peer_Influence":   "peer_influence",
}, inplace=True)

# ── Feature-level integration (NOT row-wise merge) ─────────────────────────────
print("[3/6] Performing feature-level integration …")

n_acad  = len(academic_df)
n_psych = len(psych_df)
n_final = min(n_acad, n_psych)

print(f"      Academic rows : {n_acad}")
print(f"      Psych    rows : {n_psych}")
print(f"      Final    rows : {n_final}  (using min to align)")

# Sample / truncate so both sides have the same number of rows
academic_df = academic_df.sample(n=n_final, random_state=42).reset_index(drop=True)
psych_df    = psych_df.sample(n=n_final, random_state=42).reset_index(drop=True)

# Concatenate column-wise
combined_df = pd.concat([academic_df, psych_df], axis=1)

# Final feature set as required by the specification
FINAL_FEATURES = [
    "attendance", "gpa", "study_hours",
    "stress_level", "sleep_hours", "motivation_level",
    "dropout",
]
combined_df = combined_df[FINAL_FEATURES].copy()

print(f"      Combined shape : {combined_df.shape}")

# ── Handle missing values ──────────────────────────────────────────────────────
print("[4/6] Handling missing values …")
combined_df.dropna(inplace=True)
print(f"      Shape after dropna : {combined_df.shape}")

# ── Encode categorical variables ───────────────────────────────────────────────
print("[5/6] Encoding categorical variables …")

le_motivation = LabelEncoder()
le_stress     = LabelEncoder()
motivation_was_str = pd.api.types.is_string_dtype(combined_df["motivation_level"])
stress_was_str     = pd.api.types.is_string_dtype(combined_df["stress_level"])

# --- Step A: encode string columns FIRST (before any numeric coercion) --------

# motivation_level: Low / Medium / High  → integer ordinal
if motivation_was_str:
    combined_df["motivation_level"] = le_motivation.fit_transform(
        combined_df["motivation_level"].astype(str)
    )
    print(f"      motivation_level classes : {list(le_motivation.classes_)}")
else:
    le_motivation.fit(["High", "Low", "Medium"])   # so app.py can reuse safely

# stress_level: may already be float (Stress_Index); encode only if string
if stress_was_str:
    combined_df["stress_level"] = le_stress.fit_transform(
        combined_df["stress_level"].astype(str)
    )
    print(f"      stress_level classes : {list(le_stress.classes_)}")

# --- Step B: coerce all feature columns to numeric (handles any leftover NaN) -
NUMERIC_COLS = ["attendance", "gpa", "study_hours",
                "stress_level", "sleep_hours", "motivation_level"]
for col in NUMERIC_COLS:
    combined_df[col] = pd.to_numeric(combined_df[col], errors="coerce")

combined_df.dropna(subset=NUMERIC_COLS, inplace=True)
combined_df["dropout"] = combined_df["dropout"].astype(int)
print(f"      Shape after encoding + numeric coerce: {combined_df.shape}")

# ── Persist encoders so app.py can re-use them ─────────────────────────────────
ENCODERS_PATH = os.path.join(BASE_DIR, "encoders.pkl")
encoders = {
    "motivation_was_str": motivation_was_str,
    "stress_was_str":     stress_was_str,
    "motivation_level":   le_motivation,   # always saved
    "stress_level":       le_stress,
}
with open(ENCODERS_PATH, "wb") as f:
    pickle.dump(encoders, f)

# ── Train / Test split & model training ───────────────────────────────────────
print("[6/6] Training RandomForestClassifier …")

X = combined_df.drop("dropout", axis=1)
y = combined_df["dropout"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

clf = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1,
)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print("\n" + "=" * 50)
print(f"  Test Accuracy : {acc * 100:.2f}%")
print("=" * 50)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Not Dropout", "Dropout"]))

# ── Save artefacts ─────────────────────────────────────────────────────────────
model_data = {
    "model":              clf,
    "feature_names":      list(X.columns),
    "encoders":           encoders,
    "motivation_was_str": motivation_was_str,
    "stress_was_str":     stress_was_str,
}
with open(MODEL_PATH, "wb") as f:
    pickle.dump(model_data, f)

print(f"\nModel saved -> {MODEL_PATH}")
print(f"Encoders saved -> {ENCODERS_PATH}")
print("\n[OK] Training complete. Run `python app.py` to start the web server.")
