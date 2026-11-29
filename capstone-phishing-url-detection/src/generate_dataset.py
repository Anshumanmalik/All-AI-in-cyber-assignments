"""
generate_dataset.py
-------------------
Builds a SYNTHETIC labelled URL dataset (data/urls.csv) with columns: url,label
    label = 0 -> legitimate, label = 1 -> phishing

Why synthetic?  The lab machine had no internet access, so public datasets
(PhishTank, Kaggle "Phishing Site URLs", UCI Phishing) could not be downloaded.
The generator mimics well-known characteristics of phishing URLs reported in the
literature (IP hosts, '@' symbol, brand names inside sub-domains, suspicious
TLDs, many hyphens, urgency keywords, typosquatting) and deliberately adds
OVERLAP between the classes (legitimate URLs with 'login' in the path, phishing
URLs that use https and look short/clean) so the problem is not trivially
separable.

To use a REAL dataset instead, replace data/urls.csv with any CSV that has the
columns `url` and `label` (0/1) and re-run src/train.py. Nothing else changes.

Run:  python src/generate_dataset.py
"""
import random
import string
from pathlib import Path

import pandas as pd

SEED = 42
N_PER_CLASS = 5000
random.seed(SEED)

# ----------------------------------------------------------------- vocabulary
WORDS = ("news shop travel cloud learn photo music sports health garden books "
         "maps jobs deals recipes movies tech games fashion finance cars home "
         "science art design code data market forum blog radio store video "
         "weather events school campus library research studio support help").split()
BRANDS = ["paypal", "amazon", "google", "microsoft", "apple", "facebook",
          "netflix", "sbi", "hdfcbank", "icicibank", "paytm", "instagram",
          "whatsapp", "linkedin", "dropbox", "flipkart"]
GOOD_TLDS = ["com"] * 6 + ["org", "net", "in", "co.in", "edu", "gov.in", "io", "co.uk"]
BAD_TLDS = ["xyz", "top", "tk", "ml", "ga", "cf", "click", "info", "online",
            "site", "work", "buzz", "com", "net", "support"]
PATH_WORDS = ("about contact products category article post page news index "
              "search help faq pricing blog docs download team careers events "
              "gallery archive terms privacy").split()
PHISH_KEYWORDS = ["login", "signin", "verify", "update", "secure", "account",
                  "confirm", "banking", "password", "suspend", "wallet",
                  "validate", "billing", "recover", "unlock"]
SHORTENERS = ["bit.ly", "tinyurl.com", "t.co", "goo.gl", "is.gd", "cutt.ly"]


def rnd_str(n, alphabet=string.ascii_lowercase + string.digits):
    return "".join(random.choice(alphabet) for _ in range(n))


def rnd_ip():
    return ".".join(str(random.randint(1, 254)) for _ in range(4))


def typo(word):
    """Simple typosquatting: swap a letter, double a letter, or l->1 / o->0."""
    i = random.randrange(len(word))
    mode = random.choice(["sub", "dup", "leet", "drop"])
    if mode == "leet":
        return word.replace("l", "1", 1) if "l" in word else word.replace("o", "0", 1)
    if mode == "dup":
        return word[:i] + word[i] + word[i:]
    if mode == "drop" and len(word) > 3:
        return word[:i] + word[i + 1:]
    return word[:i] + random.choice(string.ascii_lowercase) + word[i + 1:]


def query_string(k):
    return "?" + "&".join(f"{random.choice(['id','ref','q','src','page','utm'])}="
                          f"{rnd_str(random.randint(2, 10))}" for _ in range(k))


# ----------------------------------------------------------------- legitimate
def legit_url():
    scheme = "https" if random.random() < 0.88 else "http"
    name = random.choice(WORDS)
    if random.random() < 0.35:
        name += random.choice(["", "-"]) + random.choice(WORDS)
    if random.random() < 0.10:                       # popular brands, real domains
        name = random.choice(BRANDS)
    tld = "com" if name in BRANDS else random.choice(GOOD_TLDS)   # real brands use .com
    host = f"{name}.{tld}"
    if random.random() < 0.45:
        host = random.choice(["www", "blog", "mail", "docs", "shop", "m", "support"]) + "." + host
    depth = random.choices([0, 1, 2, 3, 4], [12, 30, 30, 18, 10])[0]
    path = "/" + "/".join(random.choice(PATH_WORDS) + (str(random.randint(1, 999)) if random.random() < 0.25 else "")
                          for _ in range(depth)) if depth else ""
    if random.random() < 0.10:                       # overlap: legit login-ish pages
        path = random.choice(["/login", "/account", "/signin", "/account/settings", "/help/password"])
    if path and random.random() < 0.15:
        path += random.choice([".html", ".php", ".aspx"])
    q = query_string(random.randint(1, 4)) if random.random() < 0.25 else ""
    port = ":8080" if random.random() < 0.01 else ""
    ip_host = rnd_ip() if random.random() < 0.01 else None   # rare internal tools
    if ip_host:
        host = ip_host
    return f"{scheme}://{host}{port}{path}{q}"


# ------------------------------------------------------------------- phishing
def phishing_url():
    scheme = "http" if random.random() < 0.60 else "https"
    kind = random.choices(
        ["brand_subdomain", "ip_host", "typosquat", "keyword_domain",
         "long_obfuscated", "shortener", "at_symbol", "clean_looking"],
        [24, 10, 17, 17, 10, 6, 6, 10])[0]
    brand = random.choice(BRANDS)
    kw = random.choice(PHISH_KEYWORDS)
    tld = random.choice(BAD_TLDS)

    if kind == "brand_subdomain":
        host = f"{brand}.{kw}-{rnd_str(random.randint(3, 8))}.{tld}"
        path = f"/{kw}/{rnd_str(random.randint(4, 12))}"
    elif kind == "ip_host":
        host = rnd_ip()
        path = f"/{brand}/{kw}.php"
    elif kind == "typosquat":
        host = f"{typo(brand)}.{random.choice(['com', 'net', 'in', tld])}"
        path = random.choice([f"/{kw}", f"/{kw}/index.php", "/"])
    elif kind == "keyword_domain":
        host = f"{brand}-{kw}-{random.choice(PHISH_KEYWORDS)}.{tld}"
        path = f"/{rnd_str(random.randint(3, 8))}"
    elif kind == "long_obfuscated":
        host = f"{rnd_str(random.randint(6, 12))}.{rnd_str(random.randint(4, 8))}.{tld}"
        path = "/" + "/".join(rnd_str(random.randint(5, 14)) for _ in range(random.randint(2, 5)))
        path += f"/{brand}-{kw}.html"
    elif kind == "shortener":
        host = random.choice(SHORTENERS)
        path = "/" + rnd_str(random.randint(5, 8), string.ascii_letters + string.digits)
    elif kind == "at_symbol":
        host = f"{brand}.com@{rnd_ip() if random.random() < 0.5 else rnd_str(8) + '.' + tld}"
        path = f"/{kw}"
    else:  # clean_looking : short, plain, sometimes https  -> hard negatives
        host = f"{random.choice(WORDS)}{random.choice(WORDS)}.{random.choice(['com', 'net', 'org', tld])}"
        path = random.choice(["", "/", f"/{random.choice(PATH_WORDS)}", f"/{kw}"])

    q = ""
    if random.random() < 0.30:
        q = f"?{random.choice(['session','token','user','id'])}={rnd_str(random.randint(8, 30))}"
    return f"{scheme}://{host}{path}{q}"


def main():
    rows = [(legit_url(), 0) for _ in range(N_PER_CLASS)] + \
           [(phishing_url(), 1) for _ in range(N_PER_CLASS)]
    df = pd.DataFrame(rows, columns=["url", "label"])
    df = df.drop_duplicates("url").sample(frac=1, random_state=SEED).reset_index(drop=True)
    out = Path(__file__).resolve().parents[1] / "data" / "urls.csv"
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} URLs to {out}")
    print(df["label"].value_counts().rename({0: "legitimate", 1: "phishing"}))
    print(df.sample(8, random_state=1).to_string(index=False))


if __name__ == "__main__":
    main()
