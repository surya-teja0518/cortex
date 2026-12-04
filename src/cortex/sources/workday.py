"""Workday careers sites: the public, no-login job-search JSON that every `<tenant>.wdN.myworkdayjobs.com` careers
page itself calls. Added 2026-12-02: Surya got an HR callback within hours by applying on a company's own
careers site (Accenture, Workday-backed), while 120+ LinkedIn/Naukri applications got almost no response.
Many large employers in India (NVIDIA, Wells Fargo, Optum, PwC, NCR, ...) run their careers site on Workday,
which the Greenhouse/Lever/Ashby source can't read.

Two endpoints, both what the public careers page uses:
  POST https://<tenant>.<wdN>.myworkdayjobs.com/wday/cxs/<tenant>/<site>/jobs  {"searchText", "limit", "offset"}
  GET  https://<tenant>.<wdN>.myworkdayjobs.com/wday/cxs/<tenant>/<site><externalPath>   (one posting)
Shapes checked live on NVIDIA's site (2026-12-02): search -> total, jobPostings[title, locationsText,
postedOn, externalPath, bulletFields=[req id]]; detail -> jobPostingInfo[title, jobDescription (HTML), location,
additionalLocations, startDate, jobReqId, externalUrl].

Same safety as sources/ats.py: tenant / host / site validated before any URL; 200 + JSON only, no redirects,
size-capped; every text field untrusted (HTML stripped, sanitized, injection-flagged downstream). Workday
throttles quickly (429 after ~6 fast requests), so requests to one site are >= `delay` seconds apart, a 429 waits
once and retries, a second 429 stops that site for this run (what was read is kept). Details (one request per
posting) are fetched only for NEW postings whose title passes the filters and whose location is India or
"N Locations", at most `max_details` per site per run. Read only: nothing is ever submitted.
"""
import json
import re
import time
from datetime import date, timedelta

import httpx

from cortex.sources.ats import (
    MAX_BYTES,
    TIMEOUT,
    FetchError,
    Posting,
    _any_word,
    _date,
    _s,
    html_to_text,
)

_TENANT = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")
_HOST = re.compile(r"^wd\d{1,3}$")
_SITE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")
_PATH = re.compile(r"^/job/[A-Za-z0-9_./%()-]{1,300}$")
_POSTED = re.compile(r"posted\s+(today|yesterday|(\d+)\+?\s+days?\s+ago)", re.IGNORECASE)
PAGE = 20


def site_base(tenant: str, host: str, site: str) -> str:
    if not (_TENANT.match(tenant or "") and _HOST.match(host or "") and _SITE.match(site or "")):
        raise ValueError(f"invalid Workday site {tenant!r}/{host!r}/{site!r}")
    return f"https://{tenant}.{host}.myworkdayjobs.com/wday/cxs/{tenant}/{site}"


def parse_posted(text: str, today: date) -> date | None:
    """'Posted Today' / 'Posted Yesterday' / 'Posted 7 Days Ago' / 'Posted 30+ Days Ago' -> a date (30+ = 30)."""
    m = _POSTED.search(text or "")
    if not m:
        return None
    word = m.group(1).lower()
    days = 0 if word == "today" else 1 if word == "yesterday" else int(m.group(2))
    return today - timedelta(days=days)


class _Site:
    def __init__(self, client: httpx.Client, base: str, delay: float, sleep):
        self.c, self.base, self.delay, self.sleep, self._last = client, base, delay, sleep, None

    def _call(self, method: str, url: str, body: dict | None = None):
        for attempt in range(2):
            if self._last is not None:
                self.sleep(self.delay)
            self._last = 1
            try:
                r = self.c.request(method, url, json=body, timeout=TIMEOUT, follow_redirects=False,
                                   headers={"Accept": "application/json"})
            except httpx.TimeoutException:
                raise FetchError("timeout") from None
            except httpx.HTTPError as e:
                raise FetchError(type(e).__name__) from None
            if r.status_code == 429 and attempt == 0:
                try:
                    wait = min(max(float(r.headers.get("retry-after", 60)), 5.0), 120.0)
                except ValueError:
                    wait = 60.0
                self.sleep(wait)
                continue
            if r.status_code != 200:
                raise FetchError(f"HTTP {r.status_code}" + (" (throttled: try later)" if r.status_code == 429 else
                                                            " (site name wrong?)" if r.status_code in (404, 422) else ""))
            if len(r.content) > MAX_BYTES:
                raise FetchError("response too large")
            try:
                return r.json()
            except (json.JSONDecodeError, UnicodeDecodeError):
                raise FetchError("not JSON") from None
        raise AssertionError("unreachable")

    def search(self, text: str, offset: int) -> dict:
        d = self._call("POST", f"{self.base}/jobs", {"appliedFacets": {}, "limit": PAGE, "offset": offset,
                                                      "searchText": text})
        return d if isinstance(d, dict) else {}

    def detail(self, path: str) -> dict:
        if not _PATH.match(path or ""):
            raise FetchError("bad job path")
        d = self._call("GET", f"{self.base}{path}")
        return (d.get("jobPostingInfo") if isinstance(d, dict) else None) or {}


def _req_id(p: dict) -> str:
    bf = p.get("bulletFields")
    rid = _s(bf[0]) if isinstance(bf, list) and bf else ""
    return rid if re.fullmatch(r"[A-Za-z0-9_-]{1,64}", rid) else _s(p.get("externalPath")).rsplit("_", 1)[-1][:64]


def _add_detail(s: "_Site", posting: Posting, path: str, tenant: str, host: str) -> None:
    """Location list, description, start date and (same-host only) apply URL from the posting's detail page."""
    try:
        info = s.detail(path)
    except FetchError:
        info = {}
    if not info:
        return
    extra = [_s(x) for x in info.get("additionalLocations") or [] if isinstance(x, str)]
    posting.location = "; ".join(x for x in [_s(info.get("location"))] + extra if x) or posting.location
    posting.description = html_to_text(_s(info.get("jobDescription")))
    posting.posted = _date(info.get("startDate")) or posting.posted
    ext = _s(info.get("externalUrl"))
    if re.fullmatch(rf"https://{re.escape(tenant)}\.{host}\.myworkdayjobs\.com/\S+", ext):
        posting.url = ext


def fetch_site(client: httpx.Client, tenant: str, host: str, site: str, *, searches: list[str], filters: dict,
               known: set[str], today: date, delay: float = 4.0, max_pages: int = 3, max_details: int = 15,
               need_detail: set[str] = frozenset(), sleep=time.sleep) -> tuple[list[Posting], set[str], bool]:
    """One Workday site -> (relevant postings to save, every req id the searches returned, complete).
    `known` = req ids already in the DB: they count as live but are not returned again (re-saving them without a
    description would lose it), EXCEPT those in `need_detail` (known, still to_apply, no description): once the
    new postings have had their detail pages, the rest of the `max_details` budget fetches theirs, and they are
    returned only if a description came back. (2026-12-05: Amgen had 35 new postings, 20 got none and would
    never have got one.) complete=False when a search hit max_pages: then nothing may be closed as 'gone'."""
    s = _Site(client, site_base(tenant, host, site), delay, sleep)
    url_base = f"https://{tenant}.{host}.myworkdayjobs.com/{site}"
    found: dict[str, dict] = {}
    complete = True
    for text in searches:
        for page in range(max_pages):
            d = s.search(text, page * PAGE)
            rows = [p for p in d.get("jobPostings") or [] if isinstance(p, dict) and _s(p.get("title"))]
            for p in rows:
                found.setdefault(_req_id(p), p)
            total = d.get("total") if isinstance(d.get("total"), int) else 0
            if len(rows) < PAGE or (page + 1) * PAGE >= total:
                break
        else:
            complete = False
    out, details = [], 0
    locs = filters.get("locations", [])
    later = []                                   # known postings that still lack a description
    for rid, p in found.items():
        if rid in known and rid not in need_detail:
            continue
        title, loc_text, path = _s(p["title"]), _s(p.get("locationsText")), _s(p.get("externalPath"))
        if not _any_word(title, filters.get("title_include", [])) or _any_word(title, filters.get("title_exclude", [])):
            continue
        multi = bool(re.fullmatch(r"\d+ locations", loc_text, re.IGNORECASE))
        if not (multi or _any_word(loc_text, locs)):
            continue
        posting = Posting(rid, title, loc_text, f"{url_base}{path}" if _PATH.match(path) else "",
                          posted=parse_posted(_s(p.get("postedOn")), today))
        if rid in known:
            later.append((posting, path, multi))
            continue
        if details < max_details:
            details += 1
            _add_detail(s, posting, path, tenant, host)
        if multi and not _any_word(posting.location, locs):
            continue          # "3 Locations" that turned out to be outside India (or no detail fetched)
        out.append(posting)
    for posting, path, multi in later:
        if details >= max_details:
            break
        details += 1
        _add_detail(s, posting, path, tenant, host)
        if posting.description and not (multi and not _any_word(posting.location, locs)):
            out.append(posting)
    return out, set(found), complete
