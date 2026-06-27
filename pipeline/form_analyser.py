import re
import requests
from urllib.parse import urlparse, urljoin
from bs4 import BeautifulSoup
import urllib3
urllib3.disable_warnings()

# ─────────────────────────────────────────
# FORM FIELD AND ACTION ANALYSER
# Visits a URL and analyses what the page
# collects and where it sends the data
#
# This works on ANY credential stealing page
# regardless of URL words or domain name
# ─────────────────────────────────────────

INDIAN_ANDROID_UA = (
    "Mozilla/5.0 (Linux; Android 13; Redmi Note 12) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/112.0.0.0 Mobile Safari/537.36"
)

# Map input field names to what they collect
# These patterns work across any language page
# because HTML field names are always in English
FIELD_PATTERNS = {
    # Banking credentials
    'banking_username': [
        'username', 'user_id', 'userid', 'customer_id',
        'customerid', 'cif', 'account_id', 'user-id',
        'login_id', 'loginid', 'member_id'
    ],
    'banking_password': [
        'password', 'passwd', 'pass', 'pwd',
        'login_password', 'net_password', 'ipin'
    ],
    'otp': [
        'otp', 'one_time', 'verification_code',
        'verify_code', 'token', 'tpin', 'mpin',
        'transaction_pin', 'auth_code'
    ],
    'account_number': [
        'account_no', 'account_number', 'acno',
        'acc_no', 'account', 'accno', 'acct'
    ],
    'card_number': [
        'card_number', 'cardno', 'card_no',
        'cc_number', 'ccnumber', 'pan_number',
        'debit_card', 'credit_card', 'card'
    ],
    'card_cvv': [
        'cvv', 'cvc', 'security_code',
        'card_code', 'cvv2', 'cvc2'
    ],
    'card_expiry': [
        'expiry', 'expdate', 'exp_date',
        'card_expiry', 'valid_thru', 'exp_month'
    ],
    'aadhaar': [
        'aadhaar', 'aadhar', 'uid',
        'aadhaar_number', 'aadhar_no'
    ],
    'pan': [
        'pan', 'pan_no', 'pan_number',
        'pan_card', 'income_tax_id'
    ],
    'mobile': [
        'mobile', 'phone', 'mobile_no',
        'phone_number', 'contact', 'mob'
    ],
    'email': [
        'email', 'email_id', 'emailid',
        'mail', 'e_mail'
    ],
    'dob': [
        'dob', 'date_of_birth', 'birth_date',
        'birthdate', 'birthday'
    ]
}

# Critical fields that indicate credential harvesting
# Any page collecting these is almost certainly fraud
CRITICAL_FIELDS = {
    'banking_password', 'otp', 'card_number',
    'card_cvv', 'card_expiry', 'aadhaar'
}

# Known legitimate submission domains
# If form submits here it is likely safe
SAFE_SUBMISSION_DOMAINS = {
    'sbi.co.in', 'onlinesbi.sbi',
    'hdfcbank.com', 'icicibank.com',
    'axisbank.com', 'kotak.com',
    'phonepe.com', 'paytm.com',
    'irctc.co.in', 'uidai.gov.in',
    'incometax.gov.in', 'india.gov.in',
    'razorpay.com', 'cashfree.com',
    'billdesk.com', 'ccavenue.com'
}

def fetch_page(url: str, timeout: int = 8) -> dict:
    """
    Fetch page HTML mimicking a real Indian user.
    Returns HTML content and metadata.
    """
    try:
        if '://' not in url:
            url = 'http://' + url

        response = requests.get(
            url,
            headers={
                'User-Agent': INDIAN_ANDROID_UA,
                'Accept-Language': 'hi-IN,hi;q=0.9,en-IN;q=0.8',
                'Accept': 'text/html,application/xhtml+xml',
                'Referer': 'https://www.google.com'
            },
            timeout=timeout,
            verify=False,
            allow_redirects=True
        )

        return {
            'html': response.text,
            'status_code': response.status_code,
            'final_url': response.url,
            'content_length': len(response.text),
            'error': None
        }

    except requests.exceptions.Timeout:
        return {
            'html': '',
            'status_code': 0,
            'final_url': url,
            'content_length': 0,
            'error': 'timeout'
        }
    except requests.exceptions.ConnectionError:
        return {
            'html': '',
            'status_code': 0,
            'final_url': url,
            'content_length': 0,
            'error': 'connection_failed'
        }
    except Exception as e:
        return {
            'html': '',
            'status_code': 0,
            'final_url': url,
            'content_length': 0,
            'error': str(e)
        }

def classify_field(field_name: str, field_label: str = '') -> str:
    """
    Classify what an input field collects
    based on its name and label.
    """
    # Combine name and label for better matching
    combined = (field_name + ' ' + field_label).lower()
    combined = re.sub(r'[^a-z0-9_ ]', ' ', combined)

    for category, patterns in FIELD_PATTERNS.items():
        for pattern in patterns:
            if pattern in combined:
                return category

    return 'unknown'

def extract_field_label(field, soup) -> str:
    """
    Try to find the label text for an input field.
    Labels tell us what the field is asking for
    even when the field name is obfuscated.
    """
    field_id = field.get('id', '')
    field_name = field.get('name', '')

    # Method 1: Look for <label for="field_id">
    if field_id:
        label = soup.find('label', {'for': field_id})
        if label:
            return label.get_text(strip=True)

    # Method 2: Look for label wrapping the input
    parent = field.parent
    if parent and parent.name == 'label':
        return parent.get_text(strip=True)

    # Method 3: Look for preceding label
    prev = field.find_previous_sibling('label')
    if prev:
        return prev.get_text(strip=True)

    # Method 4: Use placeholder text
    placeholder = field.get('placeholder', '')
    if placeholder:
        return placeholder

    return field_name

def analyse_forms(html: str, page_url: str) -> dict:
    """
    Analyse all forms on a page.
    Returns what the page collects and
    where it sends the data.
    """
    if not html:
        return {
            'forms_found': 0,
            'fields_collected': [],
            'critical_fields_found': [],
            'submission_destinations': [],
            'submits_to_different_domain': False,
            'submits_to_foreign_server': False,
            'risk_score': 0,
            'signals': []
        }

    try:
        soup = BeautifulSoup(html, 'lxml')
    except:
        soup = BeautifulSoup(html, 'html.parser')

    page_domain = urlparse(page_url).netloc.replace('www.', '')

    all_fields = []
    all_destinations = []
    forms_found = 0

    # ── ANALYSE EACH FORM ─────────────────
    forms = soup.find_all('form')
    forms_found = len(forms)

    for form in forms:
        # Get form submission destination
        action = form.get('action', '')
        method = form.get('method', 'get').upper()

        if action:
            # Resolve relative URLs
            if action.startswith('/') or not action.startswith('http'):
                action = urljoin(page_url, action)

            all_destinations.append({
                'url': action,
                'domain': urlparse(action).netloc.replace('www.', ''),
                'method': method
            })

        # Analyse each input field in form
        inputs = form.find_all(['input', 'select', 'textarea'])
        for inp in inputs:
            input_type = inp.get('type', 'text').lower()

            # Skip non-data fields
            if input_type in ['submit', 'button', 'reset',
                               'image', 'hidden']:
                continue

            field_name = inp.get('name', '')
            field_id = inp.get('id', '')
            field_label = extract_field_label(inp, soup)

            # Classify what this field collects
            category = classify_field(
                field_name + ' ' + field_id,
                field_label
            )

            # Password type always = credential field
            if input_type == 'password':
                category = 'banking_password'

            if category != 'unknown':
                all_fields.append(category)

    # Also check inputs outside forms
    # Some fraud pages do not use proper form tags
    all_inputs = soup.find_all('input')
    for inp in all_inputs:
        input_type = inp.get('type', 'text').lower()
        if input_type in ['submit', 'button', 'reset', 'hidden']:
            continue

        field_name = inp.get('name', '')
        field_id = inp.get('id', '')
        field_label = extract_field_label(inp, soup)
        category = classify_field(
            field_name + ' ' + field_id,
            field_label
        )

        if input_type == 'password':
            category = 'banking_password'

        if category != 'unknown' and category not in all_fields:
            all_fields.append(category)

    # Remove duplicates while preserving order
    seen = set()
    unique_fields = []
    for f in all_fields:
        if f not in seen:
            seen.add(f)
            unique_fields.append(f)

    # ── FIND CRITICAL FIELDS ──────────────
    critical_found = [
        f for f in unique_fields if f in CRITICAL_FIELDS
    ]

    # ── ANALYSE SUBMISSION DESTINATIONS ───
    submits_to_different_domain = False
    submits_to_foreign_server = False
    destination_domains = []

    for dest in all_destinations:
        dest_domain = dest['domain']
        if dest_domain:
            destination_domains.append(dest_domain)

            # Check if submits to different domain than page
            if dest_domain and page_domain:
                dest_clean = dest_domain.replace('www.', '')
                page_clean = page_domain.replace('www.', '')

                if dest_clean != page_clean:
                    # Check if destination is a known safe domain
                    if dest_clean not in SAFE_SUBMISSION_DOMAINS:
                        submits_to_different_domain = True

            # Check if foreign server
            # Simple check: not .in domain
            if dest_domain and not any(
                dest_domain.endswith(d)
                for d in ['.in', '.co.in', '.gov.in',
                          '.net.in', '.org.in']
            ):
                if dest_domain not in SAFE_SUBMISSION_DOMAINS:
                    submits_to_foreign_server = True

    # ── CALCULATE RISK SCORE ──────────────
    risk_score = 0
    signals = []

    # Critical fields found
    if 'banking_password' in critical_found:
        risk_score += 35
        signals.append(
            "Page asks for banking password"
        )

    if 'otp' in critical_found:
        risk_score += 35
        signals.append(
            "Page asks for OTP — legitimate sites never do this"
        )

    if 'card_number' in critical_found:
        risk_score += 40
        signals.append(
            "Page asks for card number"
        )

    if 'card_cvv' in critical_found:
        risk_score += 40
        signals.append(
            "Page asks for CVV — never share this"
        )

    if 'aadhaar' in critical_found:
        risk_score += 30
        signals.append(
            "Page asks for Aadhaar number"
        )

    if 'pan' in critical_found:
        risk_score += 25
        signals.append(
            "Page asks for PAN card details"
        )

    # Multiple critical fields together
    if len(critical_found) >= 2:
        risk_score += 20
        signals.append(
            f"Page collects {len(critical_found)} "
            f"sensitive data types together: "
            f"{', '.join(critical_found)}"
        )

    # Submission destination issues
    if submits_to_different_domain:
        risk_score += 45
        signals.append(
            "Form submits data to a different domain "
            "than the page — data being stolen"
        )

    if submits_to_foreign_server:
        risk_score += 30
        signals.append(
            "Form submits to a server outside India"
        )

    # No forms but URL looks suspicious
    if forms_found == 0 and len(all_inputs) == 0:
        signals.append(
            "Page has no forms — may be a redirect page"
        )

    return {
        'forms_found': forms_found,
        'fields_collected': unique_fields,
        'critical_fields_found': critical_found,
        'submission_destinations': destination_domains,
        'submits_to_different_domain': submits_to_different_domain,
        'submits_to_foreign_server': submits_to_foreign_server,
        'risk_score': min(risk_score, 100),
        'signals': signals
    }

def extract_page_text(html: str) -> str:
    """
    Extract all visible text from page.
    Used for context analysis.
    """
    if not html:
        return ''
    try:
        soup = BeautifulSoup(html, 'lxml')
        # Remove script and style elements
        for tag in soup(['script', 'style', 'meta', 'head']):
            tag.decompose()
        text = soup.get_text(separator=' ', strip=True)
        # Clean whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        return text[:2000]  # First 2000 chars enough
    except:
        return ''

def analyse_url_page(url: str, timeout: int = 8) -> dict:
    """
    Main function — fetch and analyse a page completely.
    Returns all signals from form and content analysis.
    """
    if not url or len(url) < 5:
        return {
            'page_fetched': False,
            'forms_found': 0,
            'fields_collected': [],
            'critical_fields_found': [],
            'submission_destinations': [],
            'submits_to_different_domain': False,
            'submits_to_foreign_server': False,
            'risk_score': 0,
            'signals': [],
            'page_text': '',
            'error': 'No URL provided'
        }

    # Fetch the page
    page_data = fetch_page(url, timeout)

    if page_data['error'] or not page_data['html']:
        return {
            'page_fetched': False,
            'forms_found': 0,
            'fields_collected': [],
            'critical_fields_found': [],
            'submission_destinations': [],
            'submits_to_different_domain': False,
            'submits_to_foreign_server': False,
            'risk_score': 10,
            'signals': [
                f"Could not fetch page: {page_data['error']}"
            ],
            'page_text': '',
            'error': page_data['error']
        }

    # Analyse forms
    form_analysis = analyse_forms(
        page_data['html'],
        page_data['final_url']
    )

    # Extract page text
    page_text = extract_page_text(page_data['html'])

    return {
        'page_fetched': True,
        'status_code': page_data['status_code'],
        **form_analysis,
        'page_text': page_text,
        'error': None
    }


# ─────────────────────────────────────────
# TEST
# ─────────────────────────────────────────

if __name__ == "__main__":
    test_urls = [
        "https://httpbin.org/forms/post",  # test form page
        "https://sbi.co.in",               # legitimate bank
        "http://sbi-kyc.xyz",              # fraud (offline)
    ]

    print("Testing form analyser...\n")

    for url in test_urls:
        print(f"URL: {url}")
        result = analyse_url_page(url, timeout=8)

        print(f"  Page fetched:     {result['page_fetched']}")
        print(f"  Forms found:      {result['forms_found']}")
        print(f"  Fields collected: {result['fields_collected']}")
        print(f"  Critical fields:  {result['critical_fields_found']}")
        print(f"  Diff domain sub:  {result['submits_to_different_domain']}")
        print(f"  Foreign server:   {result['submits_to_foreign_server']}")
        print(f"  Risk score:       {result['risk_score']}")
        if result['signals']:
            for s in result['signals']:
                print(f"  Signal:           {s}")
        if result['page_text']:
            print(f"  Page text:        {result['page_text'][:100]}...")
        if result.get('error'):
            print(f"  Error:            {result['error']}")
        print()