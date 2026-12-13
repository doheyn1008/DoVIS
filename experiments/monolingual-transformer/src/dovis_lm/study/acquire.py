"""Hash-pinned bulk acquisition and an offline MediaWiki dump converter."""

from contextlib import closing, nullcontext
import bz2
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
import xml.etree.ElementTree as ET

from .common import LANGUAGES, file_sha, fresh_dir, line_json, locked_jsonl, locked_stream, normalized, require_sha, text_field, write_json


AGENT = "DoVISCorpusStudy/1.0 (https://github.com/doheyn1008/DoVIS)"
QUOTES = re.compile(r"""[“”‘’〈〉《》「」『』«»"]""")
STRIP_TAGS = {"ref", "gallery", "math", "syntaxhighlight", "blockquote", "poem", "q", "cite", "table",
              "score", "source", "timeline", "imagemap"}
STRIP_LINK_PREFIX = {"category", "file", "image", "분류", "파일", "カテゴリ", "ファイル", "categoría", "archivo"}


class SameHostRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        original = urlsplit(req.full_url)
        target = urlsplit(newurl)
        if target.scheme != "https" or target.netloc != original.netloc:
            raise ValueError("Download redirect changed origin")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download(url, sha256, max_bytes, output):
    require_sha(sha256, "source SHA256")
    source = urlsplit(url)
    if source.scheme != "https" or not source.hostname or source.username or source.password or not max_bytes > 0:
        raise ValueError("Use a pinned HTTPS public source and an explicit positive byte bound")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    opener = build_opener(SameHostRedirect)
    hasher = hashlib.sha256()
    size = 0
    with tempfile.TemporaryDirectory(prefix=".download-", dir=output.parent) as temporary:
        staged = Path(temporary) / "download"
        request = Request(url, headers={"User-Agent": AGENT, "Accept-Encoding": "identity"})
        with opener.open(request, timeout=60) as response, staged.open("xb") as destination:
            while chunk := response.read(1024 * 1024):
                size += len(chunk)
                if size > max_bytes:
                    raise ValueError("Download exceeded its approved byte bound")
                hasher.update(chunk)
                destination.write(chunk)
        if hasher.hexdigest() != sha256:
            raise ValueError("Downloaded source SHA256 mismatch")
        # Link creates the destination without replacing an existing file.
        os.link(staged, output)
    return {"source": url, "sha256": sha256, "bytes": size}


def _fields(page):
    if page.findtext("{*}ns") != "0" or page.find("{*}redirect") is not None:
        return None
    matches = page.findall("{*}revision")
    if len(matches) != 1:
        return None
    revision = matches[0]
    page_id = page.findtext("{*}id")
    rev_id = revision.findtext("{*}id")
    text = revision.findtext("{*}text")
    if text is None:
        slots = revision.findall("{*}slots/{*}slot")
        main = next((slot for slot in slots if slot.get("role") == "main" or slot.findtext("{*}role") == "main"), None)
        text = None if main is None else main.findtext("{*}text")
    if not (page_id and page_id.isdecimal() and rev_id and rev_id.isdecimal() and text):
        return None
    return int(page_id), int(rev_id), text


def _prose(wikitext):
    import mwparserfromhell

    # Skip imported, language-marked or quotation-bearing pages for this source adapter.
    if (re.search(r"<\s*(?:blockquote|poem|q)\b", wikitext, flags=re.I)
            or re.search(r"{{\s*(?:lang[-|\s]|quote[-|\s]|인용문|번역|翻訳)", wikitext, flags=re.I)):
        return
    code = mwparserfromhell.parse(wikitext)
    for template in code.filter_templates(recursive=False):
        code.remove(template)
    for tag in reversed(code.filter_tags()):
        if str(tag.tag).casefold().strip() in STRIP_TAGS and code.contains(tag):
            code.remove(tag)
    for link in reversed(code.filter_wikilinks()):
        title = str(link.title).split(":", 1)
        if len(title) == 2 and title[0].casefold().strip() in STRIP_LINK_PREFIX and code.contains(link):
            code.remove(link)
    for paragraph in re.split(r"\n\s*\n", code.strip_code()):
        paragraph = normalized(paragraph)
        if 40 <= len(paragraph) <= 6000 and not QUOTES.search(paragraph) and not paragraph.startswith(("*", "#", "{|")):
            yield paragraph


def _load_clearance(connection, path, sha):
    connection.execute("CREATE TABLE approved(page INTEGER, rev INTEGER, groups_json TEXT, PRIMARY KEY (page, rev))")
    for row in locked_jsonl(path, sha):
        groups = row.get("groups")
        if (type(row.get("page")) is not int or type(row.get("revision")) is not int
                or row["page"] < 1 or row["revision"] < 1 or not text_field(row, "review")
                or row.get("training_approved") is not True
                or not isinstance(groups, list) or not groups
                or any(not isinstance(group, str) or ":" not in group for group in groups)):
            raise ValueError("Clearance needs revision-level rights and shared lineage")
        connection.execute("INSERT INTO approved VALUES (?, ?, ?)", (row["page"], row["revision"], line_json(groups)))
    connection.commit()


def wikidump(dump, dump_sha, clearance, clearance_sha, language, output):
    if language not in LANGUAGES:
        raise ValueError("Unsupported Wikipedia language")
    with fresh_dir(output) as stage, locked_stream(dump, dump_sha) as raw:
        db = stage / "clearance.sqlite"
        with closing(sqlite3.connect(db)) as connection:
            _load_clearance(connection, clearance, clearance_sha)
            stream = bz2.BZ2File(raw) if dump.suffix == ".bz2" else nullcontext(raw)
            accepted = 0
            pages = 0
            with stream as xml, (stage / "records.jsonl").open("x", encoding="utf-8", newline="\n") as dest:
                parser = ET.iterparse(xml, events=("start", "end"))
                _, root = next(parser)
                for event, item in parser:
                    if event != "end" or item.tag.split("}")[-1] != "page":
                        continue
                    fields = _fields(item)
                    if fields:
                        page, rev, content = fields
                        approved = connection.execute("SELECT groups_json FROM approved WHERE page=? AND rev=?",
                                                      (page, rev)).fetchone()
                        if approved:
                            before = accepted
                            groups = list(dict.fromkeys([*json.loads(approved[0]), f"wiki:{language}:{page}"]))
                            for index, paragraph in enumerate(_prose(content), 1):
                                dest.write(line_json({"id": f"{language}wiki-{page}-{rev}-{index}", "language": language,
                                           "groups": groups, "revision": str(rev), "text": paragraph,
                                           "reference": f"https://{language}.wikipedia.org/w/index.php?oldid={rev}"}))
                                accepted += 1
                            pages += accepted > before
                    item.clear()
                    root.remove(item)
        db.unlink()
        if not accepted:
            raise ValueError("No cleared current revisions with prose were found")
        metadata = {"format": "dovis-wikidump-prose-v1", "language": language, "dump_sha256": dump_sha,
                    "clearance_sha256": clearance_sha, "pages": pages, "paragraphs": accepted,
                    "records_sha256": file_sha(stage / "records.jsonl")}
        write_json(stage / "source-receipt.json", metadata)
    return metadata
