from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
import re
import json
from urllib.parse import urlparse
from typing import Optional
import uvicorn
import urllib3
urllib3.disable_warnings()

from pipeline.redirect_resolver import resolve_url_sync, analyse_redirect_chain
from pipeline.form_analyser import analyse_url_page
from pipeline.intent_graph import run_intent_graph

app = FastAPI(title="FraudShield ML API")

# ─────────────────────────────────────────
# LOAD MODELS ON STARTUP
# ─────────────────────────────────────────

print("Loading models...")
model1_binary = joblib.load("models/model1_binary.pkl")
model1_multi = joblib.load("models/model1_multiclass.pkl")
model1_features = joblib.load("models/model1_features.pkl")
model1_le = joblib.load("models/model1_label_encoder.pkl")
model2 = joblib.load("models/model2_sms_classifier.pkl")
print("All models loaded successfully.")

# ─────────────────────────────────────────
# INPUT SCHEMA
# ─────────────────────────────────────────

class AnalyseRequest(BaseModel):
    url: str
    sender_id: str
    sms_body: str
    timestamp: Optional[int] = None

# ─────────────────────────────────────────
# VERIFIED WHITELIST
# ─────────────────────────────────────────

VERIFIED_WHITELIST = {
    'sbi.co.in', 'onlinesbi.sbi', 'hdfcbank.com',
    'icicibank.com', 'axisbank.com', 'kotak.com',
    'pnbindia.in', 'bankofbaroda.in', 'canarabank.com',
    'uidai.gov.in', 'incometax.gov.in', 'irctc.co.in',
    'npci.org.in', 'digilocker.gov.in', 'india.gov.in',
    'phonepe.com', 'paytm.com', 'mobikwik.com',
    'airtel.in', 'jio.com', 'bsnl.co.in',
    'flipkart.com', 'amazon.in', 'swiggy.com',
    'zomato.com', 'rbi.org.in', 'sebi.gov.in',
    'epfindia.gov.in', 'passportindia.gov.in',
    'google.com', 'youtube.com', 'facebook.com'
}

def get_domain(url: str) -> str:
    try:
        parsed = urlparse(
            url if '://' in url else 'http://' + url
        )
        domain = parsed.netloc or parsed.path.split('/')[0]
        return domain.lower().replace('www.', '')
    except:
        return ''

# ─────────────────────────────────────────
# FEATURE EXTRACTION FOR MODEL 1
# ─────────────────────────────────────────

def extract_iscx_features(url: str) -> dict:
    features = {}
    try:
        parsed = urlparse(url if '://' in url else 'http://' + url)
        domain = parsed.netloc or parsed.path.split('/')[0]
        domain = domain.lower().strip().replace('www.', '')
        path = parsed.path
        query = parsed.query
        full_url = url.lower()

        domain_tokens = re.split(r'[-.]', domain)
        features['domain_token_count'] = len(domain_tokens)
        features['avgdomaintokenlen'] = np.mean([len(t) for t in domain_tokens]) if domain_tokens else 0
        features['longdomaintokenlen'] = max([len(t) for t in domain_tokens]) if domain_tokens else 0
        features['domainlength'] = len(domain)
        features['Domain_LongestWordLength'] = max([len(t) for t in domain_tokens]) if domain_tokens else 0

        path_tokens = [p for p in path.split('/') if p]
        features['path_token_count'] = len(path_tokens)
        features['avgpathtokenlen'] = np.mean([len(t) for t in path_tokens]) if path_tokens else 0
        features['pathLength'] = len(path)
        features['LongestPathTokenLength'] = max([len(t) for t in path_tokens]) if path_tokens else 0
        features['Path_LongestWordLength'] = features['LongestPathTokenLength']

        tld_map = {
            'com': 1, 'org': 2, 'net': 3, 'edu': 4,
            'gov': 5, 'co': 6, 'in': 7, 'xyz': 8,
            'top': 9, 'club': 10, 'online': 11,
            'site': 12, 'info': 13, 'biz': 14
        }
        tld = domain.split('.')[-1] if '.' in domain else ''
        features['tld'] = tld_map.get(tld, 0)

        features['urlLen'] = len(full_url)
        features['URL_Letter_Count'] = sum(c.isalpha() for c in full_url)
        features['URL_DigitCount'] = sum(c.isdigit() for c in full_url)
        features['host_letter_count'] = sum(c.isalpha() for c in domain)
        features['host_DigitCount'] = sum(c.isdigit() for c in domain)
        features['Querylength'] = len(query)
        features['URLQueries_variable'] = query.count('=')

        features['SymbolCount_URL'] = sum(c in '!@#$%^&*()+={}[]|\\:;<>?~`' for c in full_url)
        features['SymbolCount_Domain'] = sum(c in '!@#$%^&*()+={}[]|\\:;<>?~`' for c in domain)
        features['delimeter_Domain'] = domain.count('-')
        features['delimeter_path'] = path.count('/')
        features['delimeter_Count'] = full_url.count('-') + full_url.count('_')
        features['spcharUrl'] = sum(c in '@?=&#' for c in full_url)
        features['NumberofDotsinURL'] = full_url.count('.')
        features['ISIpAddressInDomainName'] = int(bool(re.match(r'\d+\.\d+\.\d+\.\d+', domain)))
        features['isPortEighty'] = int(':80' in full_url)
        features['executable'] = int(any(full_url.endswith(ext) for ext in ['.exe', '.php', '.js', '.bat']))

        url_len = max(len(full_url), 1)
        domain_len = max(len(domain), 1)
        path_len = max(len(path), 1)
        query_len = max(len(query), 1)

        features['pathurlRatio'] = len(path) / url_len
        features['ArgUrlRatio'] = len(query) / url_len
        features['argDomanRatio'] = len(query) / domain_len
        features['domainUrlRatio'] = len(domain) / url_len
        features['pathDomainRatio'] = len(path) / domain_len
        features['argPathRatio'] = len(query) / path_len

        sub_dirs = path_tokens[:-1] if len(path_tokens) > 1 else []
        sub_dir_str = '/'.join(sub_dirs)
        features['subDirLen'] = len(sub_dir_str)
        features['Directory_DigitCount'] = sum(c.isdigit() for c in sub_dir_str)
        features['Directory_LetterCount'] = sum(c.isalpha() for c in sub_dir_str)
        features['SymbolCount_Directoryname'] = sum(c in '!@#$%^&*' for c in sub_dir_str)
        features['sub-Directory_LongestWordLength'] = max([len(t) for t in sub_dirs]) if sub_dirs else 0

        filename = path_tokens[-1] if path_tokens else ''
        name_parts = filename.split('.')
        fname = name_parts[0] if name_parts else ''
        ext = name_parts[-1] if len(name_parts) > 1 else ''

        features['fileNameLen'] = len(fname)
        features['File_name_DigitCount'] = sum(c.isdigit() for c in fname)
        features['Filename_LetterCount'] = sum(c.isalpha() for c in fname)
        features['SymbolCount_FileName'] = sum(c in '!@#$%^&*' for c in fname)
        features['this.fileExtLen'] = len(ext)
        features['Extension_DigitCount'] = sum(c.isdigit() for c in ext)
        features['Extension_LetterCount'] = sum(c.isalpha() for c in ext)
        features['SymbolCount_Extension'] = sum(c in '!@#$%^&*' for c in ext)

        features['ArgLen'] = len(query)
        features['Query_DigitCount'] = sum(c.isdigit() for c in query)
        features['Query_LetterCount'] = sum(c.isalpha() for c in query)
        features['SymbolCount_Afterpath'] = sum(c in '!@#$%^&*=&' for c in query)
        features['Arguments_LongestWordLength'] = max([len(v) for v in query.split('&')]) if query else 0
        features['LongestVariableValue'] = features['Arguments_LongestWordLength']

        features['NumberRate_URL'] = sum(c.isdigit() for c in full_url) / url_len
        features['NumberRate_Domain'] = sum(c.isdigit() for c in domain) / domain_len
        features['NumberRate_DirectoryName'] = sum(c.isdigit() for c in sub_dir_str) / max(len(sub_dir_str), 1)
        features['NumberRate_FileName'] = sum(c.isdigit() for c in fname) / max(len(fname), 1)
        features['NumberRate_Extension'] = sum(c.isdigit() for c in ext) / max(len(ext), 1)
        features['NumberRate_AfterPath'] = sum(c.isdigit() for c in query) / query_len

        def entropy(s):
            if not s:
                return 0
            freq = {}
            for c in s:
                freq[c] = freq.get(c, 0) + 1
            probs = [f/len(s) for f in freq.values()]
            return -sum(p * np.log2(p) for p in probs if p > 0)

        features['Entropy_URL'] = entropy(full_url)
        features['Entropy_Domain'] = entropy(domain)
        features['Entropy_DirectoryName'] = entropy(sub_dir_str)
        features['Entropy_Filename'] = entropy(fname)
        features['Entropy_Extension'] = entropy(ext)
        features['Entropy_Afterpath'] = entropy(query)

        sensitive = ['secure', 'account', 'update', 'login', 'verify', 'bank', 'kyc', 'otp', 'password']
        features['URL_sensitiveWord'] = int(any(w in full_url for w in sensitive))
        features['CharacterContinuityRate'] = sum(c.isalpha() for c in full_url) / url_len

        features['ldl_url'] = len(re.findall(r'[a-z]\d[a-z]', full_url))
        features['ldl_domain'] = len(re.findall(r'[a-z]\d[a-z]', domain))
        features['ldl_path'] = len(re.findall(r'[a-z]\d[a-z]', path))
        features['ldl_filename'] = len(re.findall(r'[a-z]\d[a-z]', fname))
        features['ldl_getArg'] = len(re.findall(r'[a-z]\d[a-z]', query))

        features['dld_url'] = len(re.findall(r'\d[a-z]\d', full_url))
        features['dld_domain'] = len(re.findall(r'\d[a-z]\d', domain))
        features['dld_path'] = len(re.findall(r'\d[a-z]\d', path))
        features['dld_filename'] = len(re.findall(r'\d[a-z]\d', fname))
        features['dld_getArg'] = len(re.findall(r'\d[a-z]\d', query))

        features['charcompvowels'] = sum(c in 'aeiou' for c in full_url)
        features['charcompace'] = sum(c == 'a' for c in full_url)

    except Exception as e:
        features = {col: 0 for col in model1_features}

    return features

# ─────────────────────────────────────────
# SMS SIGNAL EXTRACTOR
# ─────────────────────────────────────────

FRAUD_KEYWORDS = [
    'kyc', 'update', 'verify', 'expire', 'suspend',
    'block', 'urgent', 'immediate', 'winner', 'prize',
    'reward', 'claim', 'lucky', 'congratulation',
    'otp', 'pin', 'password', 'credential', 'login',
    'click', 'link', 'secure', 'alert', 'action required',
    'account blocked', 'account suspended', 'fee', 'customs',
    'delivery held', 'pay now', 'transfer', 'refund'
]

INDIAN_BRANDS = [
    'sbi', 'hdfc', 'icici', 'axis', 'kotak', 'pnb',
    'phonepe', 'paytm', 'gpay', 'bhim', 'upi',
    'irctc', 'uidai', 'aadhaar', 'airtel', 'jio',
    'flipkart', 'amazon', 'swiggy', 'zomato', 'npci'
]

def extract_sms_signals(sms_body: str) -> dict:
    sms_lower = sms_body.lower()
    return {
        'fraud_keyword_count': sum(
            1 for kw in FRAUD_KEYWORDS if kw in sms_lower
        ),
        'brand_impersonated': next(
            (b.upper() for b in INDIAN_BRANDS if b in sms_lower),
            None
        ),
        'has_urgency': int(any(
            w in sms_lower for w in [
                'urgent', 'immediate', 'today', 'now',
                'expire', 'block', '24 hour', 'tonight'
            ]
        )),
        'requests_otp_share': int(
            'share' in sms_lower and 'otp' in sms_lower
        ),
        'requests_credentials': int(any(
            w in sms_lower for w in [
                'password', 'pin', 'credential', 'login'
            ]
        )),
        'promises_reward': int(any(
            w in sms_lower for w in [
                'winner', 'prize', 'reward', 'won',
                'lucky', 'congratulation', 'lakh', 'crore'
            ]
        )),
        'threatens_consequence': int(any(
            w in sms_lower for w in [
                'blocked', 'suspended', 'deactivated',
                'disconnected', 'legal', 'action', 'penalty'
            ]
        )),
        'has_suspicious_url': int(bool(
            re.search(
                r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+])+',
                sms_body
            )
        )),
        'sms_length': len(sms_body),
        'contains_hindi': int(bool(
            re.search(r'[\u0900-\u097F]', sms_body)
        )),
        'contains_amount': int(bool(
            re.search(r'rs\.?\s*[\d,]+|₹\s*[\d,]+', sms_lower)
        )),
    }

# ─────────────────────────────────────────
# CONTEXT MISMATCH SCORER
# ─────────────────────────────────────────

def calculate_context_mismatch(
    sms_signals: dict,
    url_type: str,
    form_collects: list = None
) -> dict:
    mismatch_score = 0
    reasons = []

    if url_type in ['phishing', 'malware', 'spam']:
        mismatch_score += 40
        reasons.append(
            f"SMS appears legitimate but URL "
            f"classified as {url_type}"
        )

    if sms_signals['brand_impersonated']:
        brand = sms_signals['brand_impersonated'].lower()
        mismatch_score += 30
        reasons.append(
            f"SMS claims to be from {brand.upper()} "
            f"but URL does not match official domain"
        )

    if not sms_signals['has_urgency'] and url_type == 'phishing':
        mismatch_score += 20
        reasons.append(
            "URL is a phishing page despite calm SMS tone"
        )

    if form_collects and sms_signals['brand_impersonated']:
        critical = [
            'banking_password', 'otp',
            'card_number', 'card_cvv'
        ]
        collected_critical = [
            f for f in form_collects if f in critical
        ]
        if collected_critical:
            mismatch_score += 35
            reasons.append(
                f"Page collects "
                f"{', '.join(collected_critical)} "
                f"beyond what SMS claimed to need"
            )

    return {
        'mismatch_score': min(mismatch_score, 100),
        'reasons': reasons
    }

# ─────────────────────────────────────────
# FINAL VERDICT ASSEMBLY
# ─────────────────────────────────────────

def assemble_verdict(
    model1_fraud_prob: float,
    model1_url_type: str,
    model2_fraud_prob: float,
    sms_signals: dict,
    mismatch: dict,
    has_url: bool,
    redirect_analysis: dict = None,
    form_analysis: dict = None,
    intent_result: dict = None
) -> dict:
    score = 0
    reasons = []

    # Redirect chain signals
    if redirect_analysis and redirect_analysis.get('risk_score', 0) > 0:
        score += redirect_analysis['risk_score'] * 0.3
        reasons.extend(redirect_analysis.get('signals', []))

    # Form analysis signals
    if form_analysis and form_analysis.get('risk_score', 0) > 0:
        score += form_analysis['risk_score'] * 0.5
        reasons.extend(form_analysis.get('signals', []))

    # Critical field combinations
    if form_analysis:
        critical = form_analysis.get('critical_fields_found', [])
        if 'banking_password' in critical and 'otp' in critical:
            score += 40
            reasons.append(
                "Page collects both password and OTP — "
                "definitive credential harvesting"
            )
        if form_analysis.get('submits_to_different_domain'):
            score += 30
            reasons.append(
                "Form submits your data to a different "
                "server — credentials being stolen"
            )

    # Intent Graph signals — primary novel signal
    if intent_result and has_url:
        delta = intent_result.get('delta_score', 0)
        if delta >= 60:
            score += 45
            reasons.append(
                f"Behavioural mismatch detected — "
                f"SMS promised "
                f"'{intent_result.get('sms_intent', 'unknown')}' "
                f"but URL behaviour does not match "
                f"(delta score: {delta})"
            )
            reasons.extend(intent_result.get('violations', []))
        elif delta >= 30:
            score += 20
            reasons.append(
                f"Partial behavioural mismatch detected "
                f"(delta score: {delta})"
            )

    # URL model
    if has_url:
        if model1_fraud_prob > 0.8:
            score += 40
            reasons.append(
                f"URL classified as {model1_url_type} "
                f"({model1_fraud_prob*100:.0f}% confidence)"
            )
        elif model1_fraud_prob > 0.5:
            score += 20
            reasons.append("URL shows suspicious patterns")

        if mismatch['mismatch_score'] > 30:
            score += mismatch['mismatch_score'] * 0.3
            reasons.extend(mismatch['reasons'])

    # SMS model
    if not has_url:
        if model2_fraud_prob > 0.6:
            score += 50
            reasons.append(
                f"SMS text shows fraud patterns "
                f"({model2_fraud_prob*100:.0f}% confidence)"
            )
        elif model2_fraud_prob > 0.4:
            score += 25
            reasons.append("SMS contains suspicious language")
    else:
        if model2_fraud_prob > 0.8:
            score += 30
            reasons.append(
                f"SMS text shows fraud patterns "
                f"({model2_fraud_prob*100:.0f}% confidence)"
            )
        elif model2_fraud_prob > 0.5:
            score += 15
            reasons.append("SMS contains suspicious language")

    # Individual SMS signals
    if sms_signals['requests_otp_share']:
        score += 40
        reasons.append("SMS asks you to share your OTP")

    if sms_signals['promises_reward'] and not has_url:
        score += 35
        reasons.append(
            "SMS promises prize or reward — "
            "classic lottery fraud pattern"
        )
    elif sms_signals['promises_reward'] and has_url:
        score += 25
        reasons.append(
            "SMS promises prize/reward with suspicious link"
        )

    if sms_signals['threatens_consequence']:
        score += 15
        reasons.append(
            "SMS threatens account suspension or legal action"
        )

    if sms_signals['brand_impersonated'] and has_url:
        score += 15
        reasons.append(
            f"SMS impersonates "
            f"{sms_signals['brand_impersonated']}"
        )

    score = min(score, 100)

    if score >= 60:
        verdict = "FRAUD"
        action = "BLOCK"
        confidence = min(0.5 + score/200, 0.99)
    elif score >= 35:
        verdict = "SUSPICIOUS"
        action = "WARN"
        confidence = 0.5 + score/200
    else:
        verdict = "SAFE"
        action = "ALLOW"
        confidence = 1 - score/100

    return {
        "verdict": verdict,
        "confidence": round(confidence, 2),
        "fraud_score": round(score, 1),
        "action": action,
        "reasons": reasons
    }

# ─────────────────────────────────────────
# WARNING TEXT GENERATOR
# ─────────────────────────────────────────

def generate_warnings(verdict: dict, brand: str = None) -> dict:
    v = verdict['verdict']

    if v == "FRAUD":
        return {
            "english": "⚠️ This is a fraud link. Do not click or share any details.",
            "hindi": "⚠️ यह एक फर्जी लिंक है। क्लिक न करें और कोई जानकारी साझा न करें।",
            "tamil": "⚠️ இது ஒரு மோசடி இணைப்பு. கிளிக் செய்யாதீர்கள்.",
            "telugu": "⚠️ ఇది మోసపూరిత లింక్. క్లిక్ చేయవద్దు.",
            "kannada": "⚠️ ಇದು ಮೋಸದ ಲಿಂಕ್. ಕ್ಲಿಕ್ ಮಾಡಬೇಡಿ."
        }
    elif v == "SUSPICIOUS":
        return {
            "english": "⚠️ This link could not be verified. Proceed with extreme caution.",
            "hindi": "⚠️ इस लिंक को सत्यापित नहीं किया जा सका। सावधानी से आगे बढ़ें।",
            "tamil": "⚠️ இந்த இணைப்பை சரிபார்க்க முடியவில்லை. கவனமாக இருங்கள்.",
            "telugu": "⚠️ ఈ లింక్‌ని ధృవీకరించలేకపోయాము. జాగ్రత్తగా ముందుకు వెళ్ళండి.",
            "kannada": "⚠️ ಈ ಲಿಂಕ್ ಅನ್ನು ಪರಿಶೀಲಿಸಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ. ಎಚ್ಚರಿಕೆಯಿಂದ ಮುಂದುವರಿಯಿರಿ."
        }
    else:
        return {
            "english": "✅ This link appears to be safe.",
            "hindi": "✅ यह लिंक सुरक्षित प्रतीत होता है।",
            "tamil": "✅ இந்த இணைப்பு பாதுகாப்பானதாக தெரிகிறது.",
            "telugu": "✅ ఈ లింక్ సురక్షితంగా కనిపిస్తోంది.",
            "kannada": "✅ ಈ ಲಿಂಕ್ ಸುರಕ್ಷಿತವಾಗಿದೆ ಎಂದು ತೋರುತ್ತದೆ."
        }

# ─────────────────────────────────────────
# MAIN ENDPOINT
# ─────────────────────────────────────────

@app.post("/ml/analyse")
async def analyse(request: AnalyseRequest):

    url = request.url.strip()
    sms_body = request.sms_body.strip()
    sender_id = request.sender_id.strip()

    has_url = bool(url and len(url) > 5)

    # ── WHITELIST CHECK ────────────────────
    if has_url:
        domain = get_domain(url)
        if domain in VERIFIED_WHITELIST:
            return {
                "url": url,
                "sender_id": sender_id,
                "verdict": "SAFE",
                "confidence": 0.99,
                "fraud_score": 0,
                "action": "ALLOW",
                "category": "verified_legitimate",
                "reasons": [
                    f"{domain} is a verified legitimate domain"
                ],
                "signals": {
                    "url_fraud_probability": 0.0,
                    "url_type": "benign",
                    "sms_fraud_probability": 0.0,
                    "context_mismatch_score": 0,
                    "sms_has_urgency": False,
                    "brand_impersonated": None,
                    "requests_otp_share": False,
                    "promises_reward": False
                },
                "form_fields_collected": [],
                "critical_fields_found": [],
                "intent_graph": None,
                "warning_text_english": "✅ This is a verified safe link.",
                "warning_text_hindi": "✅ यह एक सत्यापित सुरक्षित लिंक है।",
                "warning_text_tamil": "✅ இது சரிபார்க்கப்பட்ட பாதுகாப்பான இணைப்பு.",
                "warning_text_telugu": "✅ ఇది ధృవీకరించబడిన సురక్షిత లింక్.",
                "warning_text_kannada": "✅ ಇದು ಪರಿಶೀಲಿಸಲಾದ ಸುರಕ್ಷಿತ ಲಿಂಕ್.",
                "campaign_detected": False,
                "specific_threat": None,
                "redirect_hops": 0,
                "final_url": url
            }

    # ── REDIRECT RESOLUTION ────────────────
    redirect_result = {}
    redirect_analysis = {
        'risk_score': 0,
        'signals': [],
        'final_url': url,
        'hop_count': 0
    }

    if has_url:
        redirect_result = resolve_url_sync(url, timeout=8)
        redirect_analysis = analyse_redirect_chain(redirect_result)
        final_url = redirect_analysis['final_url']
    else:
        final_url = url

    # ── FORM AND PAGE ANALYSIS ─────────────
    form_analysis = {
        'page_fetched': False,
        'fields_collected': [],
        'critical_fields_found': [],
        'risk_score': 0,
        'signals': [],
        'submits_to_different_domain': False,
        'submits_to_foreign_server': False,
        'page_text': ''
    }

    if has_url:
        form_analysis = analyse_url_page(final_url, timeout=8)

    # ── MODEL 1: URL ANALYSIS ──────────────
    model1_fraud_prob = 0.0
    model1_url_type = "unknown"

    if has_url:
        try:
            url_features = extract_iscx_features(final_url)
            feature_df = pd.DataFrame([url_features])
            for col in model1_features:
                if col not in feature_df.columns:
                    feature_df[col] = 0
            feature_df = feature_df[model1_features]
            feature_df = feature_df.fillna(0)

            fraud_prob = model1_binary.predict_proba(
                feature_df
            )[0][1]
            model1_fraud_prob = float(fraud_prob)

            url_type_encoded = model1_multi.predict(
                feature_df
            )[0]
            model1_url_type = model1_le.inverse_transform(
                [url_type_encoded]
            )[0]

        except Exception as e:
            model1_fraud_prob = 0.5
            model1_url_type = "unknown"

    # ── MODEL 2: SMS ANALYSIS ──────────────
    model2_fraud_prob = 0.0
    try:
        sms_pred = model2.predict_proba([sms_body])[0]
        model2_fraud_prob = float(sms_pred[1])
    except Exception as e:
        model2_fraud_prob = 0.5

    # ── SMS SIGNALS ────────────────────────
    sms_signals = extract_sms_signals(sms_body)

    # ── CONTEXT MISMATCH ───────────────────
    mismatch = calculate_context_mismatch(
        sms_signals,
        model1_url_type,
        form_analysis.get('critical_fields_found', [])
    )

    # ── BEHAVIOURAL INTENT GRAPH ───────────
    intent_result = None
    if has_url:
        intent_result = run_intent_graph(
            sms_body=sms_body,
            url=final_url,
            sms_signals=sms_signals,
            form_analysis=form_analysis,
            url_type=model1_url_type,
            redirect_hops=redirect_analysis.get('hop_count', 0)
        )

    # ── FINAL VERDICT ──────────────────────
    verdict = assemble_verdict(
        model1_fraud_prob,
        model1_url_type,
        model2_fraud_prob,
        sms_signals,
        mismatch,
        has_url,
        redirect_analysis,
        form_analysis,
        intent_result
    )

    # ── WARNING TEXT ───────────────────────
    warnings = generate_warnings(
        verdict,
        sms_signals['brand_impersonated']
    )

    return {
        "url": url,
        "sender_id": sender_id,
        "verdict": verdict['verdict'],
        "confidence": verdict['confidence'],
        "fraud_score": verdict['fraud_score'],
        "action": verdict['action'],
        "category": model1_url_type,
        "reasons": verdict['reasons'],
        "signals": {
            "url_fraud_probability": round(model1_fraud_prob, 3),
            "url_type": model1_url_type,
            "sms_fraud_probability": round(model2_fraud_prob, 3),
            "context_mismatch_score": mismatch['mismatch_score'],
            "sms_has_urgency": bool(sms_signals['has_urgency']),
            "brand_impersonated": sms_signals['brand_impersonated'],
            "requests_otp_share": bool(
                sms_signals['requests_otp_share']
            ),
            "promises_reward": bool(sms_signals['promises_reward'])
        },
        "form_fields_collected": form_analysis.get(
            'fields_collected', []
        ),
        "critical_fields_found": form_analysis.get(
            'critical_fields_found', []
        ),
        "intent_graph": {
            "sms_intent": intent_result.get(
                'sms_intent', 'unknown'
            ),
            "delta_score": intent_result.get('delta_score', 0),
            "match_score": intent_result.get('match_score', 100),
            "verdict": intent_result.get('verdict', 'MATCH'),
            "violations": intent_result.get('violations', [])
        } if intent_result else None,
        "warning_text_english": warnings['english'],
        "warning_text_hindi": warnings['hindi'],
        "warning_text_tamil": warnings['tamil'],
        "warning_text_telugu": warnings['telugu'],
        "warning_text_kannada": warnings['kannada'],
        "campaign_detected": False,
        "specific_threat": (
            f"{model1_url_type} targeting "
            f"{sms_signals['brand_impersonated'] or 'user'}"
            if verdict['verdict'] == 'FRAUD' else None
        ),
        "redirect_hops": redirect_analysis.get('hop_count', 0),
        "final_url": redirect_analysis.get('final_url', url)
    }

@app.get("/health")
async def health():
    return {"status": "running", "models": "loaded"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)