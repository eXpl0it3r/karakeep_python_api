"""
Import highlights from Readwise (including Readwise Reader) into Karakeep.

The documents themselves have to be in Karakeep already, for example through
Karakeep's own "Readwise Reader" import. This script only adds the highlights.
See README.md for usage.
"""

import json
import os
import pickle
import re
import time
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import fire
import markdown
import requests
from bs4 import BeautifulSoup
from karakeep_python_api import KarakeepAPI
from rapidfuzz import fuzz, process
from tqdm import tqdm

VERSION: str = "1.0.0"

READWISE_EXPORT_URL = "https://readwise.io/api/v2/export/"
# Retries per page for server and connection errors, not for rate limits
MAX_RETRIES = 5

# Same as HIGHLIGHT_CONTEXT_LENGTH in Karakeep's
# packages/shared/utils/highlight-anchoring.ts
CONTEXT_LENGTH = 32

# Readwise has six colors, Karakeep four
COLOR_MAP = {
    "yellow": "yellow",
    "blue": "blue",
    "green": "green",
    "pink": "red",
    "orange": "red",
    "purple": "blue",
}

# Shorter quotes score too high against unrelated text to match them fuzzily
MIN_FUZZY_LENGTH = 20

# Readwise categories that never have a web page to anchor highlights in
NON_WEB_CATEGORIES = {"books", "podcasts"}

TRACKING_PARAMS = re.compile(
    r"^(utm_.*|fbclid|gclid|mc_cid|mc_eid|ref_src|ref_url)$", re.IGNORECASE
)
DIGITS = re.compile(r"\d+")
WHITESPACE = re.compile(r"[\s\ufeff]")
WHITESPACE_RUN = re.compile(r"[\s\ufeff]+")


def retry_after_seconds(value: Optional[str]) -> float:
    """Retry-After can also be a date, wait a minute then."""
    try:
        return max(1.0, float(value))
    except (TypeError, ValueError):
        return 60.0


def fetch_readwise_export(token: str, updated_after: Optional[str] = None) -> list:
    """Fetch every document with its highlights from Readwise's export API."""
    session = requests.Session()
    session.headers["Authorization"] = f"Token {token}"
    books: list = []
    cursor = None
    failures = 0
    with tqdm(desc="Fetching Readwise export", unit="page") as pbar:
        while True:
            params = {}
            if cursor:
                params["pageCursor"] = cursor
            if updated_after:
                params["updatedAfter"] = updated_after
            try:
                resp = session.get(READWISE_EXPORT_URL, params=params, timeout=60)
            except (requests.ConnectionError, requests.Timeout) as e:
                failures += 1
                if failures > MAX_RETRIES:
                    raise
                tqdm.write(f"Readwise request failed ({e}), retrying")
                time.sleep(2**failures)
                continue
            if resp.status_code == 429:
                wait = retry_after_seconds(resp.headers.get("Retry-After"))
                tqdm.write(f"Rate limited by Readwise, waiting {wait}s")
                time.sleep(wait)
                continue
            if resp.status_code >= 500 and failures < MAX_RETRIES:
                failures += 1
                tqdm.write(f"Readwise returned {resp.status_code}, retrying")
                time.sleep(2**failures)
                continue
            resp.raise_for_status()
            failures = 0
            data = resp.json()
            books.extend(data["results"])
            pbar.update(1)
            cursor = data.get("nextPageCursor")
            if not cursor:
                break
    return books


def load_readwise_books(
    export_path: str, updated_after: Optional[str], refresh: bool
) -> list:
    """
    Load the Readwise export from export_path, or fetch it when the file
    doesn't exist yet (or refresh is set) and store it there.
    """
    path = Path(export_path)
    if path.exists() and not refresh:
        print(f"Using the Readwise export in {path}")
        return json.loads(path.read_text(encoding="utf-8"))

    token = os.environ.get("READWISE_TOKEN")
    if not token:
        raise SystemExit(
            "Set READWISE_TOKEN (get one at https://readwise.io/access_token) "
            f"or put an existing export at {path}"
        )
    books = fetch_readwise_export(token, updated_after)
    # a partial export must not replace the full one that later runs reuse
    if not updated_after:
        path.write_text(
            json.dumps(books, ensure_ascii=False, indent=1), encoding="utf-8"
        )
    return books


def load_bookmarks_from_karakeep(karakeep: KarakeepAPI, cache_path: str) -> list:
    """
    Fetch all bookmarks without their content, cached in cache_path. Only the
    matched ones need the page, get_html_content loads it.
    """
    path = Path(cache_path)
    if path.exists():
        with path.open("rb") as f:
            return pickle.load(f)

    n = karakeep.get_current_user_stats()["numBookmarks"]
    all_bm: list = []
    cursor = None
    with tqdm(total=n, desc="Fetching Karakeep bookmarks") as pbar:
        while True:
            # 100 is the maximum the API allows per page
            page = karakeep.get_all_bookmarks(
                include_content=False, limit=100, cursor=cursor
            )
            all_bm.extend(page.bookmarks)
            pbar.update(len(page.bookmarks))
            cursor = page.nextCursor
            if not cursor:
                break
    if len(all_bm) != n:
        print(f"Warning: expected {n} bookmarks but got {len(all_bm)}")

    with path.open("wb") as f:
        pickle.dump(all_bm, f)
    return all_bm


def normalize_url(url: Optional[str]) -> Optional[str]:
    """
    Reduce a URL to a form that survives the usual differences between two
    services: http vs https, www., trailing slash, fragment, tracking params.
    """
    if not url:
        return None
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or not parts.netloc:
        return None
    host = parts.netloc.lower().removeprefix("www.")
    query = urlencode(
        sorted(
            (k, v)
            for k, v in parse_qsl(parts.query, keep_blank_values=True)
            if not TRACKING_PARAMS.match(k)
        )
    )
    # single-page apps route with the fragment (#/post/1, #!/post/1)
    fragment = parts.fragment if parts.fragment.startswith(("/", "!")) else ""
    return urlunsplit(("", host, parts.path.rstrip("/"), query, fragment))


def url_host(normalized_url: str) -> str:
    return urlsplit("http:" + normalized_url).hostname or ""


def readwise_book_urls(book: dict) -> list:
    """Normalized URLs of a Readwise document, without links back to Readwise."""
    urls = []
    for key in ("source_url", "unique_url"):
        url = book.get(key)
        if not url:
            continue
        try:
            host = urlsplit(url).hostname or ""
        except ValueError:
            continue
        if host == "readwise.io" or host.endswith(".readwise.io"):
            continue
        normalized = normalize_url(url)
        if normalized and normalized not in urls:
            urls.append(normalized)
    return urls


def has_content(bookmark) -> bool:
    content = bookmark.content
    return bool(
        getattr(content, "htmlContent", None)
        or getattr(content, "contentAssetId", None)
        or getattr(content, "crawlStatus", None) == "success"
    )


class BookmarkIndex:
    """Looks up the Karakeep bookmark of a Readwise document."""

    def __init__(self, bookmarks: list):
        self.by_url: dict = {}
        self.titles: list = []
        self.hosts: dict = {}
        for bm in bookmarks:
            content = bm.content
            for url in (
                getattr(content, "url", None),
                getattr(content, "sourceUrl", None),
            ):
                normalized = normalize_url(url)
                if normalized:
                    self.hosts.setdefault(bm.id, set()).add(url_host(normalized))
                # of several copies of a page, take one Karakeep could crawl
                if normalized and (
                    normalized not in self.by_url
                    or (has_content(bm) and not has_content(self.by_url[normalized]))
                ):
                    self.by_url[normalized] = bm
            for title in {bm.title, getattr(content, "title", None)}:
                if title and title.strip():
                    self.titles.append((title.strip().lower(), bm))
        self.title_strings = [title for title, _ in self.titles]

    def find(self, book: dict, title_threshold: float):
        """Return (bookmark, how it matched) or (None, why it didn't)."""
        urls = readwise_book_urls(book)
        for url in urls:
            if url in self.by_url:
                return self.by_url[url], "url"

        # a title alone is too weak to cross sites ("Introduction", "Release notes")
        book_hosts = {url_host(url) for url in urls}

        def same_site(bm) -> bool:
            bm_hosts = self.hosts.get(bm.id)
            return not book_hosts or not bm_hosts or bool(book_hosts & bm_hosts)

        wanted = {
            t.strip().lower()
            for t in (book.get("readable_title"), book.get("title"))
            if t and t.strip()
        }
        if not wanted:
            return None, "no URL or title"

        exact = {bm.id: bm for title, bm in self.titles if title in wanted}
        if exact and not any(same_site(bm) for bm in exact.values()):
            return None, "title matches a bookmark on another site"
        exact = {id_: bm for id_, bm in exact.items() if same_site(bm)}
        if len(exact) == 1:
            return next(iter(exact.values())), "title"
        if len(exact) > 1:
            return None, "title matches several bookmarks"

        matches: dict = {}
        for w in wanted:
            for title, score, i in process.extract(
                w,
                self.title_strings,
                scorer=fuzz.ratio,
                score_cutoff=title_threshold * 100,
                limit=None,
            ):
                # "Issue 523" and "Issue 524" are close, but different documents
                if DIGITS.findall(title) != DIGITS.findall(w):
                    continue
                bm = self.titles[i][1]
                if not same_site(bm):
                    continue
                matches[bm.id] = max(score, matches.get(bm.id, (0, None))[0]), bm
        if len(matches) > 1:
            return None, "title is close to several bookmarks"
        if matches:
            score, bm = next(iter(matches.values()))
            return bm, f"fuzzy title ({score / 100:.2f})"
        return None, "no matching bookmark"


@dataclass
class NormalizedText:
    """Text with whitespace runs collapsed, mapped back to the raw text."""

    text: str
    # map[i] is the raw index of normalized character i
    map: list


def normalize_with_map(raw: str) -> NormalizedText:
    """Python port of normalizeWithMap in Karakeep's highlight-anchoring.ts."""
    chars: list = []
    mapping: list = []
    in_whitespace = False
    for i, ch in enumerate(raw):
        if WHITESPACE.match(ch):
            if not in_whitespace:
                chars.append(" ")
                mapping.append(i)
                in_whitespace = True
            continue
        in_whitespace = False
        chars.append(ch)
        mapping.append(i)
    mapping.append(len(raw))
    return NormalizedText("".join(chars), mapping)


def normalize(text: str) -> str:
    return WHITESPACE_RUN.sub(" ", text)


def html_to_reader_text(html: str) -> str:
    """
    The text Karakeep's reader computes offsets against: all text nodes of
    the rendered htmlContent, concatenated.
    """
    return BeautifulSoup(html, "html.parser").get_text()


def readwise_text_to_plain(text: str) -> str:
    """Readwise keeps links and images in highlights as Markdown."""
    return BeautifulSoup(markdown.markdown(text), "html.parser").get_text()


@dataclass
class Location:
    # [start, end) in the normalized text
    start: int
    end: int
    method: str
    score: float


def earliest_fuzzy_match(
    quote: str, text: str, offset: int, min_score: float
) -> Optional[tuple]:
    """(start, end, score) of the first best fuzzy match in text[offset:]."""
    if len(text) - offset < len(quote):
        return None
    alignment = fuzz.partial_ratio_alignment(
        quote, text[offset:], score_cutoff=min_score
    )
    if alignment is None or alignment.score < min_score:
        return None
    best = (alignment.dest_start + offset, alignment.dest_end + offset, alignment.score)
    # rapidfuzz doesn't return the first of several equally good matches, so
    # keep looking in the text before the current one
    while best[0] > offset:
        before = text[offset : best[0] + len(quote) - 1]
        earlier = fuzz.partial_ratio_alignment(quote, before, score_cutoff=best[2])
        # only a strictly earlier start guarantees the loop ends
        if (
            earlier is None
            or earlier.score < best[2]
            or earlier.dest_start + offset >= best[0]
        ):
            break
        best = (earlier.dest_start + offset, earlier.dest_end + offset, earlier.score)
    return best


def locate_highlight(
    quotes: list, doc: NormalizedText, min_score: float, search_from: int
) -> Optional[Location]:
    """
    Find a highlight in the document. Exact matches (ignoring whitespace) win;
    of several, the first one after the previous highlight is taken, since
    the highlights are processed in reading order. Otherwise the best fuzzy
    match that scores at least min_score (0-100), again preferring one after
    the previous highlight. Quotes shorter than MIN_FUZZY_LENGTH only match
    exactly.

    The quotes are tried in order for an exact match, the last one is used
    for the fuzzy match.
    """
    candidates = [normalize(q).strip() for q in quotes]
    candidates = [c for c in dict.fromkeys(candidates) if c]
    if not candidates:
        return None

    for quote in candidates:
        # Readwise has a line break between paragraphs, the page's text nodes
        # often nothing at all (<p>a</p><p>b</p>)
        pattern = " ?".join(re.escape(word) for word in quote.split(" "))
        matches = list(re.finditer(pattern, doc.text))
        if matches:
            m = next((m for m in matches if m.start() >= search_from), matches[0])
            return Location(m.start(), m.end(), "exact", 100.0)

    quote = candidates[-1]
    if len(quote) < MIN_FUZZY_LENGTH:
        return None
    for offset in dict.fromkeys([search_from, 0]):
        match = earliest_fuzzy_match(quote, doc.text, offset, min_score)
        if match:
            start, end, score = match
            break
    else:
        return None
    while start < end and doc.text[start] == " ":
        start += 1
    while end > start and doc.text[end - 1] == " ":
        end -= 1
    if start >= end:
        return None
    return Location(start, end, "fuzzy", score)


def utf16_converter(text: str):
    """
    Karakeep counts offsets in UTF-16 code units like any JavaScript string,
    Python in code points. Characters outside the BMP (e.g. emoji) count twice.
    """
    astral = [i for i, ch in enumerate(text) if ord(ch) > 0xFFFF]
    return lambda i: i + bisect_left(astral, i)


@dataclass
class Span:
    start: int
    end: int
    text: str


def is_duplicate(
    existing: list, start: int, end: int, text: str, text_is_unique: bool
) -> bool:
    """
    The same text on an overlapping range. Text that occurs only once in the
    document counts anywhere, since the stored offsets of an older highlight
    can be stale after a re-crawl. Highlights without stored text only need
    to overlap.
    """
    wanted = normalize(text).strip()
    for span in existing:
        same_text = not span.text or normalize(span.text).strip() == wanted
        overlaps = span.start < end and span.end > start
        if same_text and (overlaps or (text_is_unique and span.text)):
            return True
    return False


def build_note(highlight: dict, mark_imported: bool) -> Optional[str]:
    parts = []
    if highlight.get("note"):
        parts.append(highlight["note"].strip())
    if mark_imported:
        source = highlight.get("readwise_url") or f"highlight {highlight.get('id')}"
        parts.append(f"Imported from Readwise: {source}")
    return "\n\n".join(parts) or None


def get_html_content(karakeep: KarakeepAPI, bookmark) -> Optional[str]:
    if getattr(bookmark.content, "type", None) != "link":
        return None
    content = karakeep.get_a_single_bookmark(bookmark.id, include_content=True).content
    html = getattr(content, "htmlContent", None)
    asset_id = getattr(content, "contentAssetId", None)
    if not html and asset_id:
        # large pages are stored as an asset instead of inline
        html = karakeep.get_a_single_asset(asset_id).decode("utf-8", errors="replace")
    return html


def main(
    readwise_export: str = "./readwise_export.json",
    karakeep_path: str = "./karakeep_bookmarks.temp",
    dry: bool = True,
    updated_after: Optional[str] = None,
    refresh: bool = False,
    min_score: float = 90.0,
    title_threshold: float = 0.95,
    mark_imported: bool = True,
    report_path: str = "./readwise2karakeep_report.json",
) -> None:
    """
    Import Readwise highlights into the matching Karakeep bookmarks.

    Parameters
    ----------
    readwise_export : str
        JSON file holding the Readwise export. Fetched with READWISE_TOKEN
        when it doesn't exist, reused when it does. Left alone when
        updated_after is set.
    karakeep_path : str
        Cache file for the Karakeep bookmarks, used between dry runs only.
        A real import always fetches them again and deletes the cache.
    dry : bool
        Only report what would be imported, default True.
    updated_after : str, optional
        Only import highlights Readwise changed after this ISO 8601 date.
        Implies refresh.
    refresh : bool
        Fetch the Readwise export and the Karakeep bookmarks again.
    min_score : float
        Minimum fuzzy match score (0-100) for highlights whose text isn't
        found exactly in the Karakeep copy.
    title_threshold : float
        Minimum similarity (0-1) to match a document by its title when its
        URL doesn't match any bookmark.
    mark_imported : bool
        Add a line linking to the Readwise highlight to each highlight's note.
    report_path : str
        Where to write the per-highlight report.
    """
    refresh = refresh or bool(updated_after)
    # a real import must see bookmarks added or crawled since the dry run
    if (refresh or not dry) and Path(karakeep_path).exists():
        Path(karakeep_path).unlink()
    books = load_readwise_books(readwise_export, updated_after, refresh)

    # the script works with the validated models, whatever the environment says
    karakeep = KarakeepAPI(verbose=False, disable_response_validation=False)
    index = BookmarkIndex(load_bookmarks_from_karakeep(karakeep, karakeep_path))

    report: list = []

    def record(
        book, highlight, status, detail="", bookmark=None, how=None, location=None
    ):
        report.append(
            {
                "status": status,
                "detail": detail,
                "readwise_title": book.get("readable_title") or book.get("title"),
                "readwise_url": book.get("source_url"),
                "readwise_highlight_id": highlight.get("id"),
                "highlight": highlight.get("text"),
                "karakeep_bookmark_id": bookmark.id if bookmark else None,
                "bookmark_match": how if bookmark else None,
                "match": location.method if location else None,
                "score": round(location.score, 1) if location else None,
            }
        )

    # several Readwise documents can match the same bookmark, and a dry run
    # has to see the highlights it would have created for the earlier ones
    existing_by_bookmark: dict = {}

    # the report also lists what was imported before a crash or Ctrl+C
    try:
        for book in tqdm(books, desc="Importing highlights", unit="document"):
            if book.get("is_deleted"):
                continue
            highlights = [
                h
                for h in book.get("highlights", [])
                if not h.get("is_deleted") and not h.get("is_discard") and h.get("text")
            ]
            if not highlights:
                continue

            # their URL (store page, episode) isn't where the highlights are
            if book.get("category") in NON_WEB_CATEGORIES:
                for h in highlights:
                    record(book, h, "skipped", f"category '{book.get('category')}'")
                continue

            bookmark, how = index.find(book, title_threshold)
            if bookmark is None:
                for h in highlights:
                    record(book, h, "no_bookmark", how)
                continue

            try:
                html = get_html_content(karakeep, bookmark)
                if html and bookmark.id not in existing_by_bookmark:
                    existing_by_bookmark[bookmark.id] = [
                        Span(int(h.startOffset), int(h.endOffset), h.text or "")
                        for h in karakeep.get_highlights_of_a_bookmark(bookmark.id)
                    ]
                existing = existing_by_bookmark.get(bookmark.id, [])
            except Exception as e:
                for h in highlights:
                    record(
                        book,
                        h,
                        "error",
                        f"loading the bookmark failed: {e}",
                        bookmark,
                        how,
                    )
                continue
            if not html:
                for h in highlights:
                    record(
                        book,
                        h,
                        "no_content",
                        "bookmark has no reader content",
                        bookmark,
                        how,
                    )
                continue

            raw_text = html_to_reader_text(html)
            doc = normalize_with_map(raw_text)
            to_utf16 = utf16_converter(raw_text)

            search_from = 0
            highlights.sort(
                key=lambda h: (h.get("location") is None, h.get("location") or 0)
            )
            for h in highlights:
                location = locate_highlight(
                    # the raw text keeps a literal "2. " or "# " that Markdown
                    # would turn into a list or heading
                    [h["text"], readwise_text_to_plain(h["text"])],
                    doc,
                    min_score,
                    search_from,
                )
                if location is None:
                    record(book, h, "not_found", "", bookmark, how)
                    continue

                start = doc.map[location.start]
                end = doc.map[location.end - 1] + 1
                text = raw_text[start:end]
                start16, end16 = to_utf16(start), to_utf16(end)
                occurrences = doc.text.count(normalize(text).strip())
                # Readwise's location can't tell which one was meant
                ambiguous = (
                    f"text occurs {occurrences} times, check the spot"
                    if occurrences > 1
                    else ""
                )
                if is_duplicate(existing, start16, end16, text, occurrences == 1):
                    search_from = location.end
                    record(
                        book, h, "already_exists", ambiguous, bookmark, how, location
                    )
                    continue

                if not dry:
                    try:
                        karakeep.create_a_new_highlight(
                            bookmark_id=bookmark.id,
                            start_offset=start16,
                            end_offset=end16,
                            color=COLOR_MAP.get(h.get("color") or "", "yellow"),
                            text=text,
                            note=build_note(h, mark_imported),
                            prefix=raw_text[max(0, start - CONTEXT_LENGTH) : start],
                            suffix=raw_text[end : end + CONTEXT_LENGTH],
                        )
                    except Exception as e:
                        record(book, h, "error", str(e), bookmark, how, location)
                        continue

                existing.append(Span(start16, end16, text))
                search_from = location.end
                record(
                    book,
                    h,
                    "would_import" if dry else "imported",
                    ambiguous,
                    bookmark,
                    how,
                    location,
                )
    finally:
        Path(report_path).write_text(
            json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8"
        )

    counts = Counter(r["status"] for r in report)
    fuzzy = sum(
        1
        for r in report
        if r["match"] == "fuzzy" and r["status"] in ("imported", "would_import")
    )
    print(f"\n{len(report)} highlights:")
    for status, count in counts.most_common():
        print(f"  {status}: {count}")
    if fuzzy:
        print(
            f"  ({fuzzy} of the imported ones matched fuzzily, check them in the report)"
        )

    missing = Counter(
        f"{r['readwise_title']} ({r['readwise_url'] or 'no URL'})"
        for r in report
        if r["status"] == "no_bookmark"
    )
    if missing:
        print(f"\nDocuments without a Karakeep bookmark ({len(missing)}):")
        for doc_name, count in missing.most_common(20):
            print(f"  {count:>3} highlights  {doc_name}")
        if len(missing) > 20:
            print(f"  ... and {len(missing) - 20} more, see the report")
    print(f"\nReport written to {report_path}")
    if dry:
        print("Dry run, nothing was imported. Run again with --dry=False to import.")
    else:
        Path(karakeep_path).unlink(missing_ok=True)


if __name__ == "__main__":
    fire.Fire(main)
