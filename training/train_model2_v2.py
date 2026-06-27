import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_class_weight
import joblib
import os
import json

print("=" * 50)
print("MODEL 2 - SMS CLASSIFIER (TF-IDF + Logistic Regression)")
print("=" * 50)

# ─────────────────────────────────────────
# STEP 1: LOAD DATA
# ─────────────────────────────────────────

print("\nLoading SMS dataset...")
df = pd.read_csv("data/raw/fraud_sms.csv")

print(f"Total: {len(df)}")
print(f"Fraud: {len(df[df['label']==1])}")
print(f"Legitimate: {len(df[df['label']==0])}")

# Clean
df = df.dropna(subset=['sms_text'])
df['sms_text'] = df['sms_text'].astype(str)

# ─────────────────────────────────────────
# STEP 2: WHAT IS TF-IDF
# ─────────────────────────────────────────

# TF-IDF = Term Frequency Inverse Document Frequency
#
# It converts text to numbers by measuring
# how important each word is in a document
# relative to the whole dataset.
#
# TF (Term Frequency):
#   How often does this word appear in THIS SMS?
#   "kyc" appears 2 times in a 10 word SMS = 0.2
#
# IDF (Inverse Document Frequency):
#   How rare is this word across ALL SMS?
#   "kyc" appears in 500 of 1535 SMS
#   IDF = log(1535/500) = 1.12
#   Common words like "the" get low IDF
#   Rare fraud words like "kyc" get high IDF
#
# TF-IDF = TF * IDF
#   Words that appear often in THIS SMS
#   but rarely in other SMS get high scores
#   These are the most distinctive words

# ─────────────────────────────────────────
# STEP 3: SPLIT DATA
# ─────────────────────────────────────────

X = df['sms_text'].values
y = df['label'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y  # maintain class ratio
)

print(f"\nTraining: {len(X_train)} SMS")
print(f"Testing:  {len(X_test)} SMS")
print(f"\nTraining class distribution:")
unique, counts = np.unique(y_train, return_counts=True)
for u, c in zip(unique, counts):
    label = "Legitimate" if u == 0 else "Fraud"
    print(f"  {label}: {c}")

# ─────────────────────────────────────────
# STEP 4: BUILD PIPELINE
# ─────────────────────────────────────────

# Pipeline chains two steps:
# Step 1: TF-IDF converts SMS text to numbers
# Step 2: Logistic Regression classifies those numbers

# Compute class weights to handle imbalance
classes = np.unique(y_train)
weights = compute_class_weight(
    class_weight='balanced',
    classes=classes,
    y=y_train
)
class_weight_dict = dict(zip(classes, weights))
print(f"\nClass weights: {class_weight_dict}")

pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(
        # Use both single words and pairs of words
        # "kyc expires" together is more meaningful
        # than "kyc" and "expires" separately
        ngram_range=(1, 2),

        # Ignore very rare words (typos, noise)
        min_df=2,

        # Ignore very common words (the, is, a)
        max_df=0.95,

        # Maximum number of features to use
        max_features=5000,

        # Use character-level n-grams too
        # This helps with Hindi transliteration
        # and partial word matches
        analyzer='word',

        # Lowercase everything
        lowercase=True,

        # Remove English stop words
        # (but keep Hindi words since
        # no Hindi stop word list loaded)
        stop_words=None
    )),
    ('classifier', LogisticRegression(
        # Handle class imbalance
        class_weight=class_weight_dict,

        # Strong regularisation to prevent overfitting
        C=0.5,

        # Maximum iterations
        max_iter=1000,

        # Solver that works well for text classification
        solver='lbfgs',

        random_state=42
    ))
])

# ─────────────────────────────────────────
# STEP 5: CROSS VALIDATION FIRST
# ─────────────────────────────────────────

# Cross validation tests the model on 5 different
# train/test splits to get a reliable accuracy estimate
# This catches overfitting that a single split might miss

print("\nRunning 5-fold cross validation...")
print("This tests on 5 different splits to verify accuracy...")

cv_scores = cross_val_score(
    pipeline, X, y,
    cv=5,
    scoring='f1_weighted'
)

print(f"Cross validation F1 scores: {cv_scores.round(3)}")
print(f"Mean F1: {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")

# ─────────────────────────────────────────
# STEP 6: TRAIN FINAL MODEL
# ─────────────────────────────────────────

print("\nTraining final model on full training set...")
pipeline.fit(X_train, y_train)
print("Training complete.")

# ─────────────────────────────────────────
# STEP 7: EVALUATE
# ─────────────────────────────────────────

print("\nEvaluating on test set...")
y_pred = pipeline.predict(X_test)
y_prob = pipeline.predict_proba(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"\nACCURACY: {accuracy * 100:.2f}%")

print("\nDETAILED REPORT:")
print(classification_report(
    y_test, y_pred,
    target_names=['Legitimate', 'Fraud']
))

print("CONFUSION MATRIX:")
cm = confusion_matrix(y_test, y_pred)
print(f"  True Legitimate: {cm[0][0]}")
print(f"  False Fraud:     {cm[0][1]}")
print(f"  False Legit:     {cm[1][0]}")
print(f"  True Fraud:      {cm[1][1]}")

# ─────────────────────────────────────────
# STEP 8: SHOW TOP FEATURES
# ─────────────────────────────────────────

print("\nTOP FRAUD WORDS (what makes SMS look fraudulent):")
tfidf = pipeline.named_steps['tfidf']
clf = pipeline.named_steps['classifier']
feature_names = tfidf.get_feature_names_out()
coefs = clf.coef_[0]

top_fraud_idx = np.argsort(coefs)[-20:]
top_legit_idx = np.argsort(coefs)[:20]

print("\nTop 20 fraud signal words:")
for idx in reversed(top_fraud_idx):
    print(f"  {feature_names[idx]:<30} score: {coefs[idx]:.3f}")

print("\nTop 20 legitimate signal words:")
for idx in top_legit_idx:
    print(f"  {feature_names[idx]:<30} score: {coefs[idx]:.3f}")

# ─────────────────────────────────────────
# STEP 9: TEST ON REAL EXAMPLES
# ─────────────────────────────────────────

print("\nTESTING ON REAL WORLD EXAMPLES:")
test_sms = [
    "Dear SBI customer your KYC expires today sbi-kyc.xyz",
    "Your OTP for SBI login is 847291. Valid 10 minutes. Do not share.",
    "Congratulations you won Rs.25 lakh in lucky draw claim-prize.xyz",
    "Your Flipkart order has been shipped. Track at flipkart.com",
    "URGENT your account will be blocked update now secure-update.xyz",
    "आपका SBI KYC आज समाप्त हो रहा है अभी अपडेट करें sbi-update.xyz",
    "Your electricity bill is due. Pay at bescom.org before 30 June.",
    "Pay Rs.49 customs fee to release your package delivery-fee.xyz",
]

for sms in test_sms:
    pred = pipeline.predict([sms])[0]
    prob = pipeline.predict_proba([sms])[0]
    label = "FRAUD" if pred == 1 else "SAFE"
    confidence = max(prob) * 100
    print(f"\n  SMS: {sms[:60]}...")
    print(f"  Verdict: {label} ({confidence:.1f}% confidence)")

# ─────────────────────────────────────────
# STEP 10: SAVE
# ─────────────────────────────────────────

print("\nSaving model...")
os.makedirs("models", exist_ok=True)
joblib.dump(pipeline, "models/model2_sms_classifier.pkl")

label_map = {0: "legitimate", 1: "fraud"}
with open("models/model2_label_map.json", "w") as f:
    json.dump(label_map, f)

print("Model saved to models/model2_sms_classifier.pkl")

print("\n" + "=" * 50)
print("MODEL 2 TRAINING COMPLETE")
print(f"Final Accuracy: {accuracy * 100:.2f}%")
print("=" * 50)