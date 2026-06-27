import re
from urllib.parse import urlparse

# ─────────────────────────────────────────
# BEHAVIOURAL INTENT GRAPH
#
# Novel contribution of FraudShield.
#
# Every SMS makes an implicit promise:
# "I am from X and I want you to do Y"
#
# We extract that promise as a structured object.
# Then we observe what the URL actually does.
# The gap between promise and reality = fraud signal.
#
# This catches zero-day fraud that no blacklist
# has ever seen — purely from behavioural mismatch.
# ─────────────────────────────────────────

# What each SMS category promises
# and what a legitimate URL should do
INTENT_TEMPLATES = {
    'kyc_update': {
        'claimed_action': 'identity verification',
        'expected_data': ['identity_proof'],
        'expected_domain_type': 'official_bank',
        'should_not_collect': [
            'banking_password', 'otp',
            'card_number', 'card_cvv'
        ],
        'urgency_type': 'compliance'
    },
    'account_alert': {
        'claimed_action': 'account security notification',
        'expected_data': [],
        'expected_domain_type': 'official_bank',
        'should_not_collect': [
            'banking_password', 'otp',
            'card_number', 'card_cvv'
        ],
        'urgency_type': 'security'
    },
    'bill_payment': {
        'claimed_action': 'bill payment',
        'expected_data': ['mobile', 'account_number'],
        'expected_domain_type': 'official_utility',
        'should_not_collect': [
            'banking_password', 'otp', 'aadhaar'
        ],
        'urgency_type': 'payment'
    },
    'delivery_update': {
        'claimed_action': 'package tracking',
        'expected_data': [],
        'expected_domain_type': 'delivery_service',
        'should_not_collect': [
            'banking_password', 'otp',
            'card_number', 'card_cvv', 'aadhaar'
        ],
        'urgency_type': 'delivery'
    },
    'prize_claim': {
        'claimed_action': 'prize redemption',
        'expected_data': ['mobile', 'email'],
        'expected_domain_type': 'any',
        'should_not_collect': [
            'banking_password', 'card_number', 'card_cvv'
        ],
        'urgency_type': 'reward'
    },
    'otp_message': {
        'claimed_action': 'authentication',
        'expected_data': [],
        'expected_domain_type': 'none',
        'should_not_collect': [],
        'urgency_type': 'auth'
    },
    'job_offer': {
        'claimed_action': 'job registration',
        'expected_data': ['mobile', 'email'],
        'expected_domain_type': 'any',
        'should_not_collect': [
            'banking_password', 'card_number',
            'card_cvv', 'aadhaar'
        ],
        'urgency_type': 'opportunity'
    },
    'government_scheme': {
        'claimed_action': 'scheme registration',
        'expected_data': ['mobile', 'aadhaar'],
        'expected_domain_type': 'government',
        'should_not_collect': [
            'banking_password', 'card_number', 'card_cvv'
        ],
        'urgency_type': 'benefit'
    },
    'unknown': {
        'claimed_action': 'unknown',
        'expected_data': [],
        'expected_domain_type': 'any',
        'should_not_collect': [],
        'urgency_type': 'none'
    }
}

# SMS patterns that reveal intent category
SMS_INTENT_PATTERNS = {
    'kyc_update': [
        'kyc', 'know your customer', 'kyc update',
        'kyc expire', 'kyc pending', 'kyc verify',
        'kyc complete', 'kyc mandatory'
    ],
    'account_alert': [
        'account suspend', 'account block', 'account deactivat',
        'account expire', 'unusual activity', 'suspicious login',
        'security alert', 'account verify'
    ],
    'bill_payment': [
        'electricity bill', 'power bill', 'water bill',
        'gas bill', 'bill due', 'bill overdue',
        'bill payment', 'disconnection', 'recharge'
    ],
    'delivery_update': [
        'package', 'parcel', 'delivery', 'shipment',
        'courier', 'customs', 'order', 'tracking',
        'dispatch', 'out for delivery'
    ],
    'prize_claim': [
        'winner', 'won', 'prize', 'lucky draw',
        'congratulation', 'reward', 'selected',
        'gift', 'cash prize', 'lottery'
    ],
    'otp_message': [
        'otp', 'one time password', 'verification code',
        'do not share', 'valid for', 'minutes'
    ],
    'job_offer': [
        'job', 'vacancy', 'hiring', 'recruitment',
        'salary', 'work from home', 'employment',
        'selected for', 'interview'
    ],
    'government_scheme': [
        'pm scheme', 'government scheme', 'yojana',
        'subsidy', 'benefit', 'ration card',
        'aadhar link', 'jan dhan'
    ]
}

def classify_sms_intent(sms_body: str) -> str:
    """
    Classify what the SMS claims to be about.
    Returns an intent category.
    """
    sms_lower = sms_body.lower()

    scores = {category: 0 for category in SMS_INTENT_PATTERNS}

    for category, patterns in SMS_INTENT_PATTERNS.items():
        for pattern in patterns:
            if pattern in sms_lower:
                scores[category] += 1

    best_category = max(scores, key=scores.get)

    if scores[best_category] == 0:
        return 'unknown'

    return best_category

def build_expected_behaviour(
    sms_intent: str,
    claimed_brand: str = None
) -> dict:
    """
    Build structured prediction of what a legitimate
    URL should look like based on SMS intent.

    This is the LEFT side of the Intent Graph.
    What the SMS PROMISED.
    """
    template = INTENT_TEMPLATES.get(
        sms_intent,
        INTENT_TEMPLATES['unknown']
    )

    return {
        'sms_intent': sms_intent,
        'claimed_brand': claimed_brand,
        'claimed_action': template['claimed_action'],
        'expected_data_types': template['expected_data'],
        'should_not_collect': template['should_not_collect'],
        'expected_domain_type': template['expected_domain_type'],
        'urgency_type': template['urgency_type']
    }

def build_observed_behaviour(
    url: str,
    form_analysis: dict,
    url_type: str,
    redirect_hops: int
) -> dict:
    """
    Build structured description of what the URL
    actually does based on page analysis.

    This is the RIGHT side of the Intent Graph.
    What the URL ACTUALLY DID.
    """
    domain = ''
    try:
        parsed = urlparse(
            url if '://' in url else 'http://' + url
        )
        domain = parsed.netloc.replace('www.', '')
    except:
        pass

    return {
        'actual_url_type': url_type,
        'actual_domain': domain,
        'actual_data_collected': form_analysis.get(
            'fields_collected', []
        ),
        'critical_data_collected': form_analysis.get(
            'critical_fields_found', []
        ),
        'submits_to_different_domain': form_analysis.get(
            'submits_to_different_domain', False
        ),
        'submits_to_foreign_server': form_analysis.get(
            'submits_to_foreign_server', False
        ),
        'redirect_hops': redirect_hops,
        'page_accessible': form_analysis.get(
            'page_fetched', False
        )
    }

def calculate_intent_delta(
    expected: dict,
    observed: dict
) -> dict:
    """
    Calculate the gap between what the SMS promised
    and what the URL actually does.

    Large delta = fraud.
    Small delta = likely legitimate.

    This is the core novel computation.
    No blacklist needed. No keyword matching.
    Pure behavioural comparison.
    """
    delta_score = 0
    violations = []

    # ── VIOLATION 1: Collecting forbidden data ──
    # SMS promised X but page collects Y
    # where Y is explicitly something X should not need
    forbidden = expected.get('should_not_collect', [])
    actual = observed.get('critical_data_collected', [])

    forbidden_collected = [
        f for f in actual if f in forbidden
    ]

    if forbidden_collected:
        delta_score += 40
        violations.append(
            f"SMS claimed '{expected['claimed_action']}' "
            f"but page collects "
            f"{', '.join(forbidden_collected)} — "
            f"not needed for that purpose"
        )

    # ── VIOLATION 2: URL classified as wrong type ──
    # SMS says KYC update but URL is phishing
    if observed['actual_url_type'] in [
        'phishing', 'malware', 'spam'
    ]:
        delta_score += 35
        violations.append(
            f"SMS intent was '{expected['claimed_action']}' "
            f"but URL is classified as "
            f"{observed['actual_url_type']}"
        )

    # ── VIOLATION 3: Domain mismatch for known brands ──
    # SMS says SBI but domain is not sbi.co.in
    BRAND_OFFICIAL_DOMAINS = {
        'SBI': 'sbi.co.in',
        'HDFC': 'hdfcbank.com',
        'ICICI': 'icicibank.com',
        'AXIS': 'axisbank.com',
        'KOTAK': 'kotak.com',
        'PHONEPE': 'phonepe.com',
        'PAYTM': 'paytm.com',
        'UIDAI': 'uidai.gov.in',
        'IRCTC': 'irctc.co.in',
        'AIRTEL': 'airtel.in',
        'JIO': 'jio.com'
    }

    if expected.get('claimed_brand'):
        brand = expected['claimed_brand'].upper()
        official = BRAND_OFFICIAL_DOMAINS.get(brand, '')
        actual_domain = observed.get('actual_domain', '')

        if official and actual_domain:
            official_clean = official.replace('www.', '')
            actual_clean = actual_domain.replace('www.', '')

            if (official_clean not in actual_clean and
                    actual_clean not in official_clean):
                delta_score += 35
                violations.append(
                    f"SMS claims to be from {brand} "
                    f"(official: {official}) "
                    f"but URL domain is {actual_domain}"
                )

    # ── VIOLATION 4: Data submitted to wrong server ──
    if observed.get('submits_to_different_domain'):
        delta_score += 40
        violations.append(
            "Form data submitted to a different domain "
            "than displayed — data being stolen"
        )

    if observed.get('submits_to_foreign_server'):
        delta_score += 30
        violations.append(
            "Form data submitted to server outside India"
        )

    # ── VIOLATION 5: Excessive redirects ──
    if observed.get('redirect_hops', 0) >= 3:
        delta_score += 20
        violations.append(
            f"URL redirected {observed['redirect_hops']} times "
            f"before reaching destination"
        )

    # ── VIOLATION 6: Page not accessible ──
    # Fraud pages often go offline after campaigns
    if not observed.get('page_accessible') and \
            expected['sms_intent'] != 'unknown':
        delta_score += 15
        violations.append(
            "URL is not accessible — "
            "fraud pages often go offline quickly"
        )

    # Calculate final delta score
    delta_score = min(delta_score, 100)

    # Convert to match score (inverse of delta)
    # 0 delta = 100 match (identical behaviour)
    # 100 delta = 0 match (complete mismatch)
    match_score = max(0, 100 - delta_score)

    return {
        'delta_score': delta_score,
        'match_score': match_score,
        'violations': violations,
        'expected_behaviour': expected,
        'observed_behaviour': observed,
        'verdict': (
            'SEVERE_MISMATCH' if delta_score >= 60 else
            'MODERATE_MISMATCH' if delta_score >= 30 else
            'MINOR_MISMATCH' if delta_score > 0 else
            'MATCH'
        )
    }

def run_intent_graph(
    sms_body: str,
    url: str,
    sms_signals: dict,
    form_analysis: dict,
    url_type: str,
    redirect_hops: int
) -> dict:
    """
    Main function. Runs the complete
    Behavioural Intent Graph pipeline.

    Input:  SMS text + URL analysis results
    Output: Intent delta with violations
    """

    # Step 1: Classify SMS intent
    sms_intent = classify_sms_intent(sms_body)

    # Step 2: Build expected behaviour
    expected = build_expected_behaviour(
        sms_intent,
        sms_signals.get('brand_impersonated')
    )

    # Step 3: Build observed behaviour
    observed = build_observed_behaviour(
        url,
        form_analysis,
        url_type,
        redirect_hops
    )

    # Step 4: Calculate delta
    delta = calculate_intent_delta(expected, observed)

    return {
        'sms_intent': sms_intent,
        'delta_score': delta['delta_score'],
        'match_score': delta['match_score'],
        'verdict': delta['verdict'],
        'violations': delta['violations'],
        'expected': expected,
        'observed': observed
    }


# ─────────────────────────────────────────
# TEST
# ─────────────────────────────────────────

if __name__ == "__main__":

    print("Testing Behavioural Intent Graph...\n")

    # Test 1: KYC fraud SMS
    print("TEST 1: KYC Fraud SMS")
    result = run_intent_graph(
        sms_body="Dear SBI customer your KYC expires today. Update: sbi-kyc.xyz",
        url="sbi-kyc.xyz",
        sms_signals={'brand_impersonated': 'SBI'},
        form_analysis={
            'fields_collected': ['banking_password', 'otp', 'account_number'],
            'critical_fields_found': ['banking_password', 'otp'],
            'submits_to_different_domain': True,
            'submits_to_foreign_server': True,
            'page_fetched': True
        },
        url_type='phishing',
        redirect_hops=0
    )
    print(f"  SMS Intent:    {result['sms_intent']}")
    print(f"  Delta Score:   {result['delta_score']}")
    print(f"  Match Score:   {result['match_score']}")
    print(f"  Verdict:       {result['verdict']}")
    for v in result['violations']:
        print(f"  Violation:     {v}")
    print()

    # Test 2: Legitimate OTP SMS
    print("TEST 2: Legitimate OTP SMS")
    result = run_intent_graph(
        sms_body="Your OTP for SBI login is 847291. Valid 10 minutes. Do not share.",
        url="sbi.co.in",
        sms_signals={'brand_impersonated': 'SBI'},
        form_analysis={
            'fields_collected': [],
            'critical_fields_found': [],
            'submits_to_different_domain': False,
            'submits_to_foreign_server': False,
            'page_fetched': True
        },
        url_type='benign',
        redirect_hops=0
    )
    print(f"  SMS Intent:    {result['sms_intent']}")
    print(f"  Delta Score:   {result['delta_score']}")
    print(f"  Match Score:   {result['match_score']}")
    print(f"  Verdict:       {result['verdict']}")
    print()

    # Test 3: Delivery fee fraud
    print("TEST 3: Delivery Fee Fraud")
    result = run_intent_graph(
        sms_body="Your package is held at customs. Pay Rs.49 fee: delivery-fee.xyz",
        url="delivery-fee.xyz",
        sms_signals={'brand_impersonated': None},
        form_analysis={
            'fields_collected': ['card_number', 'card_cvv', 'card_expiry'],
            'critical_fields_found': ['card_number', 'card_cvv'],
            'submits_to_different_domain': True,
            'submits_to_foreign_server': True,
            'page_fetched': True
        },
        url_type='phishing',
        redirect_hops=2
    )
    print(f"  SMS Intent:    {result['sms_intent']}")
    print(f"  Delta Score:   {result['delta_score']}")
    print(f"  Match Score:   {result['match_score']}")
    print(f"  Verdict:       {result['verdict']}")
    for v in result['violations']:
        print(f"  Violation:     {v}")
    print()

    # Test 4: Zero-day fraud
    # URL never seen before, no blacklist entry
    # But behaviour reveals it completely
    print("TEST 4: Zero-Day Fraud (never seen before)")
    result = run_intent_graph(
        sms_body="HDFC Bank: Your account needs immediate KYC verification.",
        url="totally-new-domain-2026.xyz",
        sms_signals={'brand_impersonated': 'HDFC'},
        form_analysis={
            'fields_collected': ['banking_username', 'banking_password', 'otp'],
            'critical_fields_found': ['banking_password', 'otp'],
            'submits_to_different_domain': True,
            'submits_to_foreign_server': False,
            'page_fetched': True
        },
        url_type='benign',  # model never saw this domain
        redirect_hops=1
    )
    print(f"  SMS Intent:    {result['sms_intent']}")
    print(f"  Delta Score:   {result['delta_score']}")
    print(f"  Match Score:   {result['match_score']}")
    print(f"  Verdict:       {result['verdict']}")
    for v in result['violations']:
        print(f"  Violation:     {v}")
    print()
    print("Notice: Model 1 said 'benign' for Test 4")
    print("but Intent Graph still caught it as SEVERE_MISMATCH")
    print("This is zero-day detection without any blacklist.")