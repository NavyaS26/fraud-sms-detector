import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import re
import os
from urllib.parse import urlparse
import whois
from datetime import datetime

print("=" * 50)
print("MODEL 1 - LOOKALIKE DOMAIN DETECTOR")
print("=" * 50)

# ─────────────────────────────────────────
# STEP 1: FEATURE EXTRACTION
# ─────────────────────────────────────────

# High risk TLDs used heavily by fraudsters
HIGH_RISK_TLDS = {
    '.xyz', '.top', '.club', '.online', '.site',
    '.tk', '.ml', '.ga', '.cf', '.gq', '.pw',
    '.cc', '.ws', '.biz', '.info', '.net',
    '.live', '.click', '.link', '.work', '.party'
}

LOW_RISK_TLDS = {
    '.co.in', '.gov.in', '.net.in', '.org.in',
    '.edu.in', '.ac.in', '.res.in', '.nic.in'
}

# Known Indian brand names fraudsters impersonate
INDIAN_BRANDS = [
    'sbi', 'hdfc', 'icici', 'axis', 'kotak',
    'pnb', 'canara', 'bob', 'ubi', 'indian',
    'phonepe', 'paytm', 'gpay', 'bhim', 'upi',
    'irctc', 'uidai', 'aadhaar', 'aadhar',
    'incometax', 'pan', 'passport',
    'airtel', 'jio', 'bsnl', 'vodafone',
    'flipkart', 'amazon', 'swiggy', 'zomato',
    'npci', 'rbi', 'sebi', 'epfo', 'esic'
]

# Fraud keywords commonly found in fraud domains
FRAUD_KEYWORDS = [
    'kyc', 'update', 'verify', 'secure', 'login',
    'account', 'suspend', 'block', 'expire', 'urgent',
    'alert', 'confirm', 'validate', 'authenticate',
    'reward', 'prize', 'winner', 'claim', 'free',
    'otp', 'pin', 'password', 'credential',
    'netbanking', 'banking', 'payment', 'pay',
    'refund', 'cashback', 'offer', 'lucky'
]

def get_domain_age(domain):
    """Get domain age in days. Returns -1 if cannot fetch."""
    try:
        w = whois.whois(domain)
        creation = w.creation_date
        if isinstance(creation, list):
            creation = creation[0]
        if creation:
            age = (datetime.now() - creation).days
            return max(0, age)
    except:
        pass
    return -1  # -1 means could not fetch

def extract_features(url):
    """
    Extract numerical features from a URL.
    Focused on domain-level signals only
    to avoid overfitting on URL structure.
    """
    features = {}

    try:
        parsed = urlparse(url if '://' in url else 'http://' + url)
        domain = parsed.netloc or parsed.path.split('/')[0]
        domain = domain.lower().strip()

        if domain.startswith('www.'):
            domain = domain[4:]

        # ── DOMAIN LEVEL FEATURES ONLY ────────────
        # These are genuine fraud signals
        # not just URL structure differences

        features['domain_length'] = len(domain)
        features['hyphen_count'] = domain.count('-')
        features['digit_count'] = sum(c.isdigit() for c in domain)

        # IP address as domain
        features['has_ip_address'] = int(
            bool(re.match(r'\d+\.\d+\.\d+\.\d+', domain))
        )

        # HTTPS usage
        features['is_https'] = int(url.startswith('https'))

        # Subdomain depth
        parts = domain.split('.')
        features['subdomain_count'] = max(0, len(parts) - 2)

        # ── TLD FEATURES ──────────────────────────

        tld = '.' + domain.split('.')[-1] if '.' in domain else ''
        features['tld_high_risk'] = int(tld in HIGH_RISK_TLDS)
        features['tld_low_risk'] = int(
            domain.endswith('.co.in') or
            domain.endswith('.gov.in') or
            domain.endswith('.net.in') or
            domain.endswith('.org.in')
        )

        # ── BRAND IMPERSONATION FEATURES ──────────

        brand_found = False
        brand_name = ""
        for brand in INDIAN_BRANDS:
            if brand in domain:
                brand_found = True
                brand_name = brand
                break

        features['contains_brand_name'] = int(brand_found)

        if brand_found:
            official_domains = {
                'sbi': 'sbi.co.in',
                'hdfc': 'hdfcbank.com',
                'icici': 'icicibank.com',
                'axis': 'axisbank.com',
                'kotak': 'kotak.com',
                'phonepe': 'phonepe.com',
                'paytm': 'paytm.com',
                'irctc': 'irctc.co.in',
                'uidai': 'uidai.gov.in',
                'airtel': 'airtel.in',
                'jio': 'jio.com',
                'flipkart': 'flipkart.com',
                'amazon': 'amazon.in',
            }
            official = official_domains.get(brand_name, "")
            features['brand_on_official_domain'] = int(
                domain == official or
                domain.endswith('.' + official)
            )
        else:
            features['brand_on_official_domain'] = 0

        # ── FRAUD KEYWORD IN DOMAIN ONLY ──────────
        # Only check domain, not path
        # Avoids overfitting on URL structure

        keyword_count = sum(
            1 for kw in FRAUD_KEYWORDS if kw in domain
        )
        features['fraud_keyword_count'] = keyword_count
        features['has_fraud_keyword'] = int(keyword_count > 0)

        # ── STRUCTURAL FRAUD PATTERNS ─────────────

        # brand-keyword.badtld pattern
        features['brand_hyphen_keyword'] = int(
            brand_found and
            '-' in domain and
            any(kw in domain for kw in FRAUD_KEYWORDS)
        )

        # Legitimate domain used as subdomain of fraud domain
        # e.g. sbi.co.in.fraud.xyz
        features['domain_in_domain_spoof'] = int(
            bool(re.search(
                r'(sbi\.co\.in|hdfcbank\.com|icicibank\.com|'
                r'axisbank\.com|uidai\.gov\.in|irctc\.co\.in)',
                domain
            ))
        )

        # Too many hyphens in domain
        features['excessive_hyphens'] = int(domain.count('-') >= 2)

        # Suspiciously long domain name
        features['long_domain'] = int(len(domain) > 25)

        # Domain has both brand name and fraud keyword
        features['brand_and_keyword'] = int(
            brand_found and keyword_count > 0
        )

        # Numeric heavy domain
        # Legitimate domains rarely have many digits
        features['numeric_heavy'] = int(
            sum(c.isdigit() for c in domain) > 3
        )

    except Exception as e:
        features = {
            'domain_length': 0, 'hyphen_count': 0,
            'digit_count': 0, 'has_ip_address': 0,
            'is_https': 0, 'subdomain_count': 0,
            'tld_high_risk': 0, 'tld_low_risk': 0,
            'contains_brand_name': 0,
            'brand_on_official_domain': 0,
            'fraud_keyword_count': 0,
            'has_fraud_keyword': 0,
            'brand_hyphen_keyword': 0,
            'domain_in_domain_spoof': 0,
            'excessive_hyphens': 0,
            'long_domain': 0,
            'brand_and_keyword': 0,
            'numeric_heavy': 0
        }

    return features

# ─────────────────────────────────────────
# STEP 2: LOAD AND PREPARE DATA
# ─────────────────────────────────────────

print("\nLoading datasets...")
fraud_df = pd.read_csv("data/raw/fraud_urls.csv")
safe_df = pd.read_csv("data/raw/safe_urls.csv")

print(f"Fraud URLs: {len(fraud_df)}")
print(f"Safe URLs: {len(safe_df)}")

# Balance the dataset
# We have 17288 fraud and 15045 safe
# Take equal amounts of each for balanced training
min_count = min(len(fraud_df), len(safe_df))
fraud_sample = fraud_df.sample(n=min_count, random_state=42)
safe_sample = safe_df.sample(n=min_count, random_state=42)

print(f"\nBalanced dataset: {min_count} fraud + {min_count} safe")

# Combine
combined = pd.concat([fraud_sample, safe_sample], ignore_index=True)
combined = combined.sample(frac=1, random_state=42)  # shuffle

print(f"Total training samples: {len(combined)}")

# ─────────────────────────────────────────
# STEP 3: EXTRACT FEATURES FROM ALL URLS
# ─────────────────────────────────────────

print("\nExtracting features from URLs...")
print("This will take a few minutes...")
print("(Skipping WHOIS lookups for speed — domain age added later)")

features_list = []
labels = []
errors = 0

for idx, row in combined.iterrows():
    try:
        url = str(row['url'])
        label = int(row['label'])
        features = extract_features(url)
        features_list.append(features)
        labels.append(label)
    except Exception as e:
        errors += 1

    # Progress update every 5000 URLs
    if (idx + 1) % 5000 == 0:
        print(f"  Processed {idx + 1}/{len(combined)} URLs...")

print(f"Feature extraction complete.")
print(f"Successful: {len(features_list)}")
print(f"Errors: {errors}")

# Convert to DataFrame
X = pd.DataFrame(features_list)
y = np.array(labels)

print(f"\nFeature matrix shape: {X.shape}")
print(f"Features used: {list(X.columns)}")

# ─────────────────────────────────────────
# STEP 4: TRAIN TEST SPLIT
# ─────────────────────────────────────────

print("\nSplitting into train and test sets...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,      # 80% train, 20% test
    random_state=42,
    stratify=y          # maintain fraud/safe ratio in both sets
)

print(f"Training set: {len(X_train)} samples")
print(f"Test set: {len(X_test)} samples")

# ─────────────────────────────────────────
# STEP 5: TRAIN RANDOM FOREST
# ─────────────────────────────────────────

print("\nTraining Random Forest...")
print("This takes 2-3 minutes...")

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,           # reduced from 20
    min_samples_split=10,   # increased from 5
    min_samples_leaf=5,     # increased from 2
    max_features='sqrt',    # only use subset of features per tree
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)
print("Training complete.")

# ─────────────────────────────────────────
# STEP 6: EVALUATE
# ─────────────────────────────────────────

print("\nEvaluating model...")
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
print(f"\nACCURACY: {accuracy * 100:.2f}%")

print("\nDETAILED REPORT:")
print(classification_report(
    y_test, y_pred,
    target_names=['Safe', 'Fraud']
))

print("CONFUSION MATRIX:")
cm = confusion_matrix(y_test, y_pred)
print(f"  True Safe (correct):    {cm[0][0]}")
print(f"  False Fraud (wrong):    {cm[0][1]}")
print(f"  False Safe (missed):    {cm[1][0]}")
print(f"  True Fraud (correct):   {cm[1][1]}")

# Feature importance
print("\nTOP 10 MOST IMPORTANT FEATURES:")
importances = pd.DataFrame({
    'feature': X.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)
print(importances.head(10).to_string(index=False))

# ─────────────────────────────────────────
# STEP 7: SAVE MODEL
# ─────────────────────────────────────────

print("\nSaving model...")
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/model1_lookalike.pkl")
joblib.dump(list(X.columns), "models/model1_features.pkl")
print("Model saved to models/model1_lookalike.pkl")
print("Features saved to models/model1_features.pkl")

print("\n" + "=" * 50)
print("MODEL 1 TRAINING COMPLETE")
print(f"Final Accuracy: {accuracy * 100:.2f}%")
print("=" * 50)