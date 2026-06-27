import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import joblib
import os

print("=" * 50)
print("MODEL 1 V2 - URL CLASSIFIER (ISCX-URL-2016)")
print("=" * 50)

# ─────────────────────────────────────────
# STEP 1: LOAD ISCX DATASET
# ─────────────────────────────────────────

print("\nLoading ISCX-URL-2016 dataset...")
df = pd.read_csv("data/raw/All.csv")
print(f"Total URLs: {len(df)}")
print(f"Features: {df.shape[1] - 1}")
print(f"\nLabel distribution:")
print(df['URL_Type_obf_Type'].value_counts())

# ─────────────────────────────────────────
# STEP 2: PREPARE FOR BROAD DETECTION
# ─────────────────────────────────────────

# We want broad fraud detection
# So we classify as:
#   0 = benign (safe)
#   1 = fraud (everything else)
# This makes the model work broadly
# catching phishing, malware, spam, defacement

print("\nCreating binary labels...")
print("  benign → 0 (safe)")
print("  phishing, malware, spam, defacement → 1 (fraud)")

df['label'] = df['URL_Type_obf_Type'].apply(
    lambda x: 0 if x == 'benign' else 1
)

print(f"\nBinary distribution:")
print(f"  Safe (benign):  {len(df[df['label']==0])}")
print(f"  Fraud (others): {len(df[df['label']==1])}")

# Also keep multiclass labels for detailed output
le = LabelEncoder()
df['label_multi'] = le.fit_transform(df['URL_Type_obf_Type'])
print(f"\nMulticlass labels: {dict(zip(le.classes_, le.transform(le.classes_)))}")

# ─────────────────────────────────────────
# STEP 3: FEATURE SELECTION
# ─────────────────────────────────────────

# Drop label columns
feature_cols = [col for col in df.columns
                if col not in ['URL_Type_obf_Type', 'label', 'label_multi']]

X = df[feature_cols].copy()
y_binary = df['label'].values
y_multi = df['label_multi'].values

# Handle missing values
# Replace NaN with 0 (missing feature = not present)
X = X.fillna(0)

# Replace infinite values
X = X.replace([np.inf, -np.inf], 0)

print(f"\nFeature matrix: {X.shape}")
print(f"Features used: {len(feature_cols)}")

# ─────────────────────────────────────────
# STEP 4: TRAIN TEST SPLIT
# ─────────────────────────────────────────

X_train, X_test, y_train, y_test = train_test_split(
    X, y_binary,
    test_size=0.2,
    random_state=42,
    stratify=y_binary
)

X_train_m, X_test_m, y_train_m, y_test_m = train_test_split(
    X, y_multi,
    test_size=0.2,
    random_state=42,
    stratify=y_multi
)

print(f"\nTraining set: {len(X_train)}")
print(f"Test set: {len(X_test)}")

# ─────────────────────────────────────────
# STEP 5: TRAIN BINARY CLASSIFIER
# Primary model: safe vs fraud (broad)
# ─────────────────────────────────────────

print("\nTraining Binary Classifier (Safe vs Fraud)...")
print("Random Forest on 79 ISCX features...")

binary_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features='sqrt',
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)

binary_model.fit(X_train, y_train)
y_pred = binary_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"\nBINARY ACCURACY: {accuracy * 100:.2f}%")
print("\nDETAILED REPORT:")
print(classification_report(
    y_test, y_pred,
    target_names=['Safe', 'Fraud']
))

cm = confusion_matrix(y_test, y_pred)
print("CONFUSION MATRIX:")
print(f"  True Safe:    {cm[0][0]}")
print(f"  False Fraud:  {cm[0][1]}")
print(f"  False Safe:   {cm[1][0]}")
print(f"  True Fraud:   {cm[1][1]}")

# ─────────────────────────────────────────
# STEP 6: TRAIN MULTICLASS CLASSIFIER
# Secondary model: what TYPE of fraud
# ─────────────────────────────────────────

print("\nTraining Multiclass Classifier (Fraud Type)...")

multi_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features='sqrt',
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)

multi_model.fit(X_train_m, y_train_m)
y_pred_m = multi_model.predict(X_test_m)

accuracy_m = accuracy_score(y_test_m, y_pred_m)
print(f"\nMULTICLASS ACCURACY: {accuracy_m * 100:.2f}%")
print("\nDETAILED REPORT:")
print(classification_report(
    y_test_m, y_pred_m,
    target_names=le.classes_
))

# ─────────────────────────────────────────
# STEP 7: TOP FEATURES
# ─────────────────────────────────────────

print("\nTOP 15 MOST IMPORTANT FEATURES:")
importances = pd.DataFrame({
    'feature': feature_cols,
    'importance': binary_model.feature_importances_
}).sort_values('importance', ascending=False)
print(importances.head(15).to_string(index=False))

# ─────────────────────────────────────────
# STEP 8: CROSS VALIDATION
# ─────────────────────────────────────────

print("\nRunning 5-fold cross validation...")
cv_scores = cross_val_score(
    binary_model, X, y_binary,
    cv=5, scoring='f1_weighted', n_jobs=-1
)
print(f"CV F1 scores: {cv_scores.round(3)}")
print(f"Mean F1: {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")

# ─────────────────────────────────────────
# STEP 9: SAVE MODELS
# ─────────────────────────────────────────

print("\nSaving models...")
os.makedirs("models", exist_ok=True)

joblib.dump(binary_model, "models/model1_binary.pkl")
joblib.dump(multi_model, "models/model1_multiclass.pkl")
joblib.dump(feature_cols, "models/model1_features.pkl")
joblib.dump(le, "models/model1_label_encoder.pkl")

print("Binary model → models/model1_binary.pkl")
print("Multiclass model → models/model1_multiclass.pkl")
print("Features → models/model1_features.pkl")
print("Label encoder → models/model1_label_encoder.pkl")

print("\n" + "=" * 50)
print("MODEL 1 V2 TRAINING COMPLETE")
print(f"Binary Accuracy: {accuracy * 100:.2f}%")
print(f"Multiclass Accuracy: {accuracy_m * 100:.2f}%")
print("=" * 50)