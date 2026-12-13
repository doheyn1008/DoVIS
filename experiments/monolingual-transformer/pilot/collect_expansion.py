"""Collect pinned Korean Wikipedia candidates for the bounded comparison pilot."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
import random
import re
import time
import unicodedata as ud
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

WIKI = "https://ko.wikipedia.org"
AGENT = "DoVISCorpusPilot/0.2 (https://github.com/doheyn1008/DoVIS)"
CATEGORIES = {
    "생활": ("가구", "주방용품", "한국의 음식", "의류", "생활용품", "식기", "공구", "가전제품"),
    "교통": ("교통수단", "대중교통", "자전거", "철도 차량", "도로 교통", "항공", "수상 교통", "교통 시설"),
    "문화": ("악기", "도서관", "인쇄", "민속놀이", "한국의 건축물", "문화유산", "공예", "한국의 문화"),
    "자연": ("기상 현상", "나무", "강", "대한민국의 산", "화산", "지형", "곤충", "새"),
}
SUPPLEMENT = {
    "생활": ("가전제품", "음료", "빵", "조리기구", "주거", "장난감", "신발", "조명", "스포츠 장비", "문구"),
    "교통": ("선박", "항공기", "철도 교통", "고속도로", "교량", "철도역", "철도 노선", "철도 시설", "항공 교통"),
    "문화": ("박물관", "출판", "문학", "예술", "건축", "서적", "현악기", "공연 예술", "한국의 문화유산"),
    "자연": ("기후", "바다", "하천", "산맥", "섬", "지구과학", "식물학", "포유류", "기상학", "광물", "숲"),
}
PRIORITY = {
    "생활": ("전자제품", "한국 요리", "가구", "스포츠 장비", "음료", "빵", "의류", "악세사리", "장난감", "식품"),
    "교통": ("교통수단", "철도 노선", "대중교통", "철도 차량", "교량", "항공기", "선박", "고속도로"),
    "문화": ("박물관", "문화유산", "한국의 건축물", "한국의 문화유산", "사회문화", "민속", "한국 문학", "출판", "예술"),
    "자연": ("기후", "바다", "하천", "산맥", "섬", "지구과학", "식물학", "포유류", "기상학", "광물", "숲"),
}
BLOCK = {"aside", "blockquote", "caption", "dl", "figure", "footer", "nav", "ol",
         "script", "style", "sup", "table", "ul"}
QUOTES = re.compile(r"""[“”‘’〈〉《》「」『』«»„‟‹›\"']""")
CONTEXTUAL = re.compile(r"다음(?:과 같다|의 목록|의 표| 그림| 도표)|(?:위|아래)(?:의)? (?:그림|표|사진)|더 자세한 내용")
SENSITIVE = re.compile(r"주민등록번호|전화번호는|유해.{0,8}치료|공복에.{0,15}(?:마시면|먹으면)|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")


class Prose(HTMLParser):
    def __init__(self):
        super().__init__()
        self.blocked = []
        self.paragraph = None
        self.paragraphs = []
        self.inline_quote = False

    def handle_starttag(self, tag, attrs):
        if tag in BLOCK:
            self.blocked.append(tag)
        elif tag == "p" and not self.blocked:
            self.paragraph = []
            self.inline_quote = False
        elif tag == "q" and self.paragraph is not None:
            self.inline_quote = True
        elif tag == "br" and self.paragraph is not None and not self.blocked:
            self.paragraph.append(" ")

    def handle_endtag(self, tag):
        if self.blocked and tag == self.blocked[-1]:
            self.blocked.pop()
        elif tag == "p" and self.paragraph is not None and not self.blocked:
            raw = "".join(self.paragraph)
            value = ud.normalize("NFC", " ".join(raw.split()))
            self.paragraphs.append((value, self.inline_quote))
            self.paragraph = None

    def handle_data(self, value):
        if not self.blocked and self.paragraph is not None:
            self.paragraph.append(value)


def validate_url(url, endpoint):
    target = urlsplit(url)
    if target.scheme != "https" or target.netloc != "ko.wikipedia.org":
        raise ValueError("Unexpected Wikimedia host or protocol")
    if endpoint.startswith("/w/rest.php/v1/revision/") and target.path != endpoint:
        raise ValueError("Wikimedia changed the requested revision endpoint")


class WikiRedirect(HTTPRedirectHandler):
    def __init__(self, endpoint):
        self.endpoint = endpoint

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validate_url(newurl, self.endpoint)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def request(endpoint, params=None):
    url = WIKI + endpoint + ("?" + urlencode(params, encoding="utf-8") if params else "")
    opener = build_opener(WikiRedirect(endpoint))
    for attempt in range(4):
        time.sleep(0.75)
        try:
            req = Request(url, headers={"User-Agent": AGENT, "Accept-Encoding": "identity"})
            with opener.open(req, timeout=30) as reply:
                validate_url(reply.geturl(), endpoint)
                payload = reply.read(8_000_001)
            if len(payload) > 8_000_000:
                raise ValueError("Unexpected Wikimedia response size")
            return payload
        except (HTTPError, URLError, TimeoutError) as exc:
            if isinstance(exc, HTTPError) and exc.code not in (429, 500, 502, 503, 504):
                raise
            if attempt == 3:
                raise
            wait = 2 ** (attempt + 1)
            if isinstance(exc, HTTPError) and exc.code in (429, 503):
                retry_after = exc.headers.get("Retry-After")
                if retry_after:
                    if retry_after.isdecimal():
                        wait = max(wait, int(retry_after))
                    else:
                        wait = max(wait, (parsedate_to_datetime(retry_after) - datetime.now(timezone.utc)).total_seconds())
                else:
                    wait = max(wait, 30 * (attempt + 1))
                print("Wikimedia paused the request; retrying after", round(wait), "seconds", flush=True)
            time.sleep(wait)


def action(**params):
    return json.loads(request("/w/api.php", {"action": "query", "format": "json", "formatversion": 2, **params}))


def discover(excluded, per_topic, categories):
    membership = {}
    used = set(excluded)
    for topic, sources in categories.items():
        found = set()
        for category in sources:
            result = action(list="categorymembers", cmtitle="분류:" + category,
                            cmnamespace=0, cmtype="page", cmlimit=150)
            for row in result.get("query", {}).get("categorymembers", []):
                found.add(int(row["pageid"]))
        order = sorted(found - used)
        random.Random(17).shuffle(order)
        for pid in order[:per_topic]:
            membership[pid] = topic
            used.add(pid)
    return membership


def source_lock(membership):
    result = []
    pids = sorted(membership)
    for start in range(0, len(pids), 45):
        rows = action(pageids="|".join(map(str, pids[start:start + 45])), prop="revisions|pageprops",
                      rvprop="ids|timestamp|size", ppprop="disambiguation").get("query", {}).get("pages", [])
        for page in rows:
            if (page.get("missing", False) or "disambiguation" in page.get("pageprops", {})
                    or not page.get("revisions")):
                continue
            revision = page["revisions"][0]
            result.append({"page_id": page["pageid"], "title": page["title"], "revision": revision["revid"],
                           "revision_time": revision["timestamp"], "revision_size": revision.get("size", 0),
                           "topic": membership[page["pageid"]]})
    return sorted(result, key=lambda row: (row["topic"], row["page_id"]))


def reject(text, inline_quote):
    if not 66 <= len(text) <= 1400:
        return "length"
    if inline_quote or QUOTES.search(text):
        return "quotation-or-title"
    if CONTEXTUAL.search(text):
        return "figure-list-or-link-context"
    if SENSITIVE.search(text):
        return "contact-or-medical-prescription"
    normalized = ud.normalize("NFKC", text)
    letters = [c for c in normalized if c.isalpha()]
    if len(letters) < 35 or any(not ud.name(c, "").startswith("HANGUL") for c in letters):
        return "non-Hangul-or-insufficient-language"
    if not text.endswith((".", "?", "!", "。")):
        return "incomplete-prose"
    return None


def fetch_page(row):
    rev = row["revision"]
    raw = request(f"/w/rest.php/v1/revision/{rev}/html")
    parser = Prose()
    parser.feed(raw.decode("utf-8"))
    rejected = Counter()
    candidates = []
    for n, (text, has_quote) in enumerate(parser.paragraphs, 1):
        reason = reject(text, has_quote)
        if reason:
            rejected[reason] += 1
            continue
        candidates.append({"id": f"kowiki-{row['page_id']}-{rev}-p{n}",
                           "family": f"kowiki-{row['page_id']}", "language": "ko", "text": text})
    return {
        **row,
        "reference": f"{WIKI}/w/index.php?oldid={rev}",
        "history": f"{WIKI}/w/index.php?title={quote(row['title'])}&action=history",
        "html_sha256": sha256(raw).hexdigest(),
        "rejected": dict(rejected),
        "candidates": candidates,
    }


def collect(output, exclusions, per_topic, categories, prioritize_length=False):
    if not 1 <= per_topic <= 180:
        raise ValueError("Require a bounded per-topic candidate count")
    output.mkdir(parents=True, exist_ok=False)
    excluded = set()
    for exclusion in exclusions:
        values = json.loads(exclusion.read_bytes())
        excluded.update(int(row["page_id"]) for row in (values["pages"] if isinstance(values, dict) else values))
    pool = 800 if prioritize_length else per_topic
    lock = source_lock(discover(excluded, pool, categories))
    if prioritize_length:
        prioritized = []
        for topic in categories:
            group = [row for row in lock if row["topic"] == topic]
            prioritized.extend(sorted(group, key=lambda row: (-row["revision_size"], row["page_id"]))[:per_topic])
        lock = prioritized
    (output / "sources.json").write_text(json.dumps(lock, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Source revisions:", len(lock), Counter(row["topic"] for row in lock), flush=True)
    stats = defaultdict(lambda: [0, 0, 0])
    with (output / "pages.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
        def attempt(page):
            try:
                return fetch_page(page)
            except (HTTPError, URLError, TimeoutError, ValueError) as error:
                return {**page, "error": str(error), "candidates": []}

        for count, candidate in enumerate(lock, 1):
            page = attempt(candidate)
            stream.write(json.dumps(page, ensure_ascii=False) + "\n")
            stream.flush()
            counts = stats[page["topic"]]
            counts[0] += bool(page["candidates"])
            counts[1] += len(page["candidates"])
            counts[2] += sum(len(row["text"]) for row in page["candidates"])
            if count % 40 == 0:
                print("Fetched", count, dict(stats), flush=True)
    print(dict(stats), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prior-lock", type=Path, required=True, action="append")
    parser.add_argument("--per-topic", type=int, default=125)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--supplement", action="store_true")
    variant.add_argument("--priority", action="store_true")
    opts = parser.parse_args()
    categories = PRIORITY if opts.priority else SUPPLEMENT if opts.supplement else CATEGORIES
    collect(opts.output, opts.prior_lock, opts.per_topic, categories, prioritize_length=opts.priority)
