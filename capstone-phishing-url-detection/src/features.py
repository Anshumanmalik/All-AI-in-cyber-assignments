"""
features.py
-----------
Lexical / host-based feature extraction for URLs.  No network lookups are
needed (no WHOIS / DNS / page content), so the model can score a URL instantly.
"""
import math
import re
from collections import Counter
from urllib.parse import urlparse

import pandas as pd

SUSPICIOUS_KEYWORDS = ["login", "signin", "verify", "update", "secure", "account",
                       "confirm", "banking", "password", "suspend", "wallet",
                       "validate", "billing", "recover", "unlock"]
BRAND_NAMES = ["paypal", "amazon", "google", "microsoft", "apple", "facebook",
               "netflix", "sbi", "hdfcbank", "icicibank", "paytm", "instagram",
               "whatsapp", "linkedin", "dropbox", "flipkart"]
SUSPICIOUS_TLDS = {"xyz", "top", "tk", "ml", "ga", "cf", "click", "info",
                   "online", "site", "work", "buzz", "support"}
SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "is.gd", "cutt.ly"}
IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
SPECIAL_CHARS = "@?=&%#~_+$!*'(),;:"

FEATURE_NAMES = [
    "url_length", "host_length", "path_length", "query_length",
    "num_dots", "num_hyphens_host", "num_hyphens_url", "num_digits",
    "digit_ratio", "num_special_chars", "has_at_symbol", "has_ip_host",
    "is_https", "num_subdomains", "suspicious_tld", "is_shortener",
    "keyword_count", "brand_in_host", "brand_in_path", "brand_not_in_domain",
    "url_entropy", "num_query_params", "path_depth", "has_port",
    "has_double_slash_in_path", "uppercase_ratio", "longest_token_length",
]


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def extract_features(url: str) -> dict:
    url = str(url).strip()
    parsed = urlparse(url if "://" in url else "http://" + url)
    netloc = parsed.netloc
    host = netloc.split("@")[-1].split(":")[0].lower()      # strip user-info and port
    path, query = parsed.path, parsed.query
    labels = host.split(".")
    tld = labels[-1] if labels else ""
    # registered domain (approx.): last two labels (last three for co.in, co.uk, gov.in)
    if len(labels) >= 3 and ".".join(labels[-2:]) in {"co.in", "co.uk", "gov.in", "ac.in"}:
        reg_domain = ".".join(labels[-3:])
    else:
        reg_domain = ".".join(labels[-2:])
    sub_part = host[: -len(reg_domain)] if host.endswith(reg_domain) else host
    lowered = url.lower()
    is_ip = bool(IP_RE.match(host))

    brand_in_host = any(b in host for b in BRAND_NAMES)
    brand_in_path = any(b in (path + query).lower() for b in BRAND_NAMES)
    brand_in_reg = any(b == reg_domain.split(".")[0] for b in BRAND_NAMES)
    tokens = re.split(r"[^a-zA-Z0-9]+", url)

    f = {
        "url_length": len(url),
        "host_length": len(host),
        "path_length": len(path),
        "query_length": len(query),
        "num_dots": url.count("."),
        "num_hyphens_host": host.count("-"),
        "num_hyphens_url": url.count("-"),
        "num_digits": sum(ch.isdigit() for ch in url),
        "digit_ratio": sum(ch.isdigit() for ch in url) / max(len(url), 1),
        "num_special_chars": sum(url.count(c) for c in SPECIAL_CHARS),
        "has_at_symbol": int("@" in url),
        "has_ip_host": int(is_ip),
        "is_https": int(parsed.scheme == "https"),
        "num_subdomains": 0 if is_ip else max(len(labels) - len(reg_domain.split(".")), 0),
        "suspicious_tld": int(tld in SUSPICIOUS_TLDS),
        "is_shortener": int(host in SHORTENERS),
        "keyword_count": sum(lowered.count(k) for k in SUSPICIOUS_KEYWORDS),
        "brand_in_host": int(brand_in_host),
        "brand_in_path": int(brand_in_path),
        # brand name appears in the host but the registered domain is NOT that brand
        "brand_not_in_domain": int(brand_in_host and not brand_in_reg),
        "url_entropy": _entropy(url),
        "num_query_params": len([p for p in query.split("&") if p]) if query else 0,
        "path_depth": len([p for p in path.split("/") if p]),
        "has_port": int(":" in netloc.split("@")[-1]),
        "has_double_slash_in_path": int("//" in path),
        "uppercase_ratio": sum(ch.isupper() for ch in url) / max(len(url), 1),
        "longest_token_length": max((len(t) for t in tokens), default=0),
    }
    return f


def build_feature_frame(urls) -> pd.DataFrame:
    return pd.DataFrame([extract_features(u) for u in urls], columns=FEATURE_NAMES)


if __name__ == "__main__":
    demo = ["https://www.google.com/search?q=cats",
            "http://paypal.secure-login-x9f2.xyz/verify/a8Fk2pQ",
            "http://192.168.4.7/paypal/login.php"]
    print(build_feature_frame(demo).T.to_string())
