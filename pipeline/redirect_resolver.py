import asyncio
import re
from urllib.parse import urlparse
from playwright.async_api import async_playwright
import requests
import urllib3
urllib3.disable_warnings()

# ─────────────────────────────────────────
# REDIRECT RESOLVER
# Follows any URL to its final destination
# Mimics a real Indian Android user
# so fraud pages show their real content
# ─────────────────────────────────────────

INDIAN_ANDROID_UA = (
    "Mozilla/5.0 (Linux; Android 13; Redmi Note 12) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/112.0.0.0 Mobile Safari/537.36"
)

URL_SHORTENERS = {
    'bit.ly', 'tinyurl.com', 'goo.gl', 't.co',
    'ow.ly', 'is.gd', 'buff.ly', 'short.url',
    'tiny.cc', 'rb.gy', 'cutt.ly', 'snip.ly'
}

async def resolve_url(url: str, timeout: int = 10) -> dict:
    if not url or len(url) < 5:
        return {
            'final_url': url,
            'redirect_chain': [],
            'redirect_count': 0,
            'is_shortened': False,
            'page_title': '',
            'error': 'URL too short or empty'
        }

    if '://' not in url:
        url = 'http://' + url

    redirect_chain = [url]
    is_shortened = False

    try:
        parsed = urlparse(url)
        domain = parsed.netloc.lower().replace('www.', '')
        if domain in URL_SHORTENERS:
            is_shortened = True
    except:
        pass

    try:
        session = requests.Session()
        session.headers.update({
            'User-Agent': INDIAN_ANDROID_UA,
            'Accept-Language': 'hi-IN,hi;q=0.9,en-IN;q=0.8,en;q=0.7',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
        })

        response = session.get(
            url,
            allow_redirects=True,
            timeout=timeout,
            verify=False
        )

        chain = [r.url for r in response.history] + [response.url]
        final_url = response.url

        return {
            'final_url': str(final_url),
            'redirect_chain': [str(u) for u in chain],
            'redirect_count': len(chain) - 1,
            'is_shortened': is_shortened,
            'status_code': response.status_code,
            'page_title': extract_title(response.text),
            'error': None
        }

    except requests.exceptions.SSLError:
        try:
            response = session.get(
                url,
                allow_redirects=True,
                timeout=timeout,
                verify=False
            )
            return {
                'final_url': str(response.url),
                'redirect_chain': [url, str(response.url)],
                'redirect_count': 1,
                'is_shortened': is_shortened,
                'status_code': response.status_code,
                'page_title': extract_title(response.text),
                'error': 'SSL certificate invalid'
            }
        except Exception as e:
            pass

    except requests.exceptions.Timeout:
        return {
            'final_url': url,
            'redirect_chain': [url],
            'redirect_count': 0,
            'is_shortened': is_shortened,
            'page_title': '',
            'error': 'Connection timed out — suspicious'
        }

    except requests.exceptions.ConnectionError:
        return {
            'final_url': url,
            'redirect_chain': [url],
            'redirect_count': 0,
            'is_shortened': is_shortened,
            'page_title': '',
            'error': 'Could not connect to domain'
        }

    except Exception as e:
        return {
            'final_url': url,
            'redirect_chain': [url],
            'redirect_count': 0,
            'is_shortened': is_shortened,
            'page_title': '',
            'error': str(e)
        }

def extract_title(html: str) -> str:
    try:
        match = re.search(
            r'<title[^>]*>(.*?)</title>',
            html,
            re.IGNORECASE | re.DOTALL
        )
        if match:
            return match.group(1).strip()[:200]
    except:
        pass
    return ''

def resolve_url_sync(url: str, timeout: int = 10) -> dict:
    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        result = loop.run_until_complete(
            resolve_url(url, timeout)
        )
        loop.close()
        return result
    except Exception as e:
        return {
            'final_url': url,
            'redirect_chain': [url],
            'redirect_count': 0,
            'is_shortened': False,
            'page_title': '',
            'error': str(e)
        }

# ─────────────────────────────────────────
# RISK SIGNALS FROM REDIRECT CHAIN
# ─────────────────────────────────────────

def analyse_redirect_chain(result: dict) -> dict:
    signals = []
    risk_score = 0

    chain = result.get('redirect_chain', [])
    final_url = result.get('final_url', '')
    error = result.get('error', '')

    # 3+ redirects is suspicious
    # 1-2 is normal for legitimate sites
    hop_count = result.get('redirect_count', 0)
    if hop_count >= 3:
        risk_score += 30
        signals.append(
            f"URL redirects {hop_count} times — "
            f"hiding real destination"
        )

    # URL shortener used
    if result.get('is_shortened'):
        risk_score += 20
        signals.append(
            "URL shortener used to hide real destination"
        )

    # Domain changed during redirect
    # Strip www prefix before comparing
    # www.google.com and google.com are the same
    if len(chain) >= 2:
        try:
            first_domain = urlparse(chain[0]).netloc
            final_domain = urlparse(final_url).netloc

            first_clean = first_domain.replace('www.', '')
            final_clean = final_domain.replace('www.', '')

            if first_clean != final_clean:
                risk_score += 25
                signals.append(
                    f"URL redirected from {first_domain} "
                    f"to completely different domain {final_domain}"
                )
        except:
            pass

    # SSL error
    if error and 'SSL' in str(error):
        risk_score += 20
        signals.append(
            "SSL certificate invalid or missing"
        )

    # Connection failed
    if error and 'connect' in str(error).lower():
        risk_score += 15
        signals.append(
            "Could not connect to domain — may be offline"
        )

    # Timeout
    if error and 'timeout' in str(error).lower():
        risk_score += 15
        signals.append(
            "Domain timed out — suspicious behaviour"
        )

    return {
        'risk_score': min(risk_score, 100),
        'signals': signals,
        'final_url': final_url,
        'hop_count': hop_count
    }


# ─────────────────────────────────────────
# TEST
# ─────────────────────────────────────────

if __name__ == "__main__":
    test_urls = [
        "https://sbi.co.in",
        "https://bit.ly/3xKj9p",
        "http://sbi-kyc.xyz",
        "https://google.com",
    ]

    print("Testing redirect resolver...\n")

    for url in test_urls:
        print(f"URL: {url}")
        result = resolve_url_sync(url, timeout=8)
        analysis = analyse_redirect_chain(result)

        print(f"  Final URL:     {result['final_url']}")
        print(f"  Hops:          {result['redirect_count']}")
        print(f"  Shortened:     {result['is_shortened']}")
        print(f"  Page title:    {result['page_title'][:50]}")
        print(f"  Risk score:    {analysis['risk_score']}")
        if analysis['signals']:
            for s in analysis['signals']:
                print(f"  Signal:        {s}")
        if result['error']:
            print(f"  Error:         {result['error']}")
        print()