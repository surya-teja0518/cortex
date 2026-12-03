"""Discover with LinkedIn/Naukri, apply on the company's own careers site (Surya's decision, 2026-12-02).

Why: his one careers-site application (Accenture) got an HR callback within hours; 120+ LinkedIn/Naukri applications
got ~none. LinkedIn still finds far more companies (581 in 14 days) than anyone could list, and 72% of its
postings say "apply on company website" anyway. So:

1. `record_apply_types`: LinkedIn's applyType (EXTERNAL | EASY_APPLY) per posting, from the Apify rows.
2. `discover`: companies that keep appearing in the LinkedIn/Naukri feed get probed for a PUBLIC careers board:
   Greenhouse (verified by the board's own name), Lever / Ashby (slug == the company name, board not empty),
   or the curated Workday list (config sources.careers.workday_sites: Workday site names can't be guessed
   safely). Found boards join the daily careers-site fetch (`discovered_boards`). Unauthenticated GETs only,
   capped per run, >= 0.5 s apart; 'none' results are re-checked after 30 days.
3. `link_careers`: a LinkedIn/Naukri job gets the URL of the SAME posting on that company's board (title match
   against the board's rows already fetched into `jobs`), so no extra web request.
4. `set_applied_via`: how Surya applied (careers / easy_apply / referral / recruiter / other), for the
   response-rate-by-channel report.
Nothing here applies anywhere or logs in. Posting text stays untrusted (it went through the usual sanitizer).
"""
import re
import time
from datetime import UTC, date, datetime, timedelta

import httpx
from sqlalchemy import func, select

from cortex.db.schema import CareerSiteRow, JobChannelRow, JobRow

VIA = ("careers", "easy_apply", "referral", "recruiter", "other")
_SUFFIX = re.compile(r"\b(in india|india|north america|pvt|private|ltd|limited|inc|llc|llp|plc|corp|corporation|"
                     r"co|gmbh|the)\b", re.IGNORECASE)
_SLUG = re.compile(r"^[a-z0-9][a-z0-9-]{1,62}$")
_TITLE_NOISE = {"india", "hyderabad", "bengaluru", "bangalore", "pune", "chennai", "mumbai", "noida", "gurgaon",
                "gurugram", "remote", "hybrid", "onsite", "i", "ii", "iii", "iv", "1", "2", "3", "4", "the", "and", "of",
                "for", "a", "an", "with", "to", "in"}
_JOB_HOSTS = ("boards.greenhouse.io", "job-boards.greenhouse.io", "jobs.lever.co", "jobs.ashbyhq.com",
              ".myworkdayjobs.com")


def company_key(name: str) -> str:
    """'Adobe India Pvt. Ltd.' -> 'adobe'; 'Morgan Stanley' -> 'morgan stanley'. Comparison key only."""
    t = re.sub(r"[^a-z0-9& ]+", " ", (name or "").lower()).replace("&", " and ")
    return re.sub(r"\s+", " ", _SUFFIX.sub(" ", t)).strip()[:120]


def title_tokens(title: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9+#]+", (title or "").lower()) if w not in _TITLE_NOISE}


def title_match(a: str, b: str) -> float:
    ta, tb = title_tokens(a), title_tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


# ---------- 1. apply type ----------

def _channel(session, user_id: str, source: str, external_id: str, cache: dict | None = None) -> JobChannelRow:
    key = (source, external_id)
    if cache is not None and key in cache:
        return cache[key]
    row = session.scalar(select(JobChannelRow).where(JobChannelRow.user_id == user_id, JobChannelRow.source == source,
                                                     JobChannelRow.external_id == external_id))
    if row is None:
        row = JobChannelRow(user_id=user_id, source=source, external_id=external_id)
        session.add(row)
    if cache is not None:
        cache[key] = row
    return row


def record_apply_types(session, user_id: str, types: dict[tuple[str, str], str]) -> int:
    if not types:
        return 0
    existing = {(r.source, r.external_id): r for r in session.scalars(
        select(JobChannelRow).where(JobChannelRow.user_id == user_id))}
    for key, t in types.items():
        row = existing.get(key)
        if row is None:
            row = existing[key] = JobChannelRow(user_id=user_id, source=key[0], external_id=key[1])
            session.add(row)
        row.apply_type = t
    return len(types)


# ---------- 2. discover careers boards ----------

def _get_json(client: httpx.Client, url: str):
    try:
        r = client.get(url, timeout=15, follow_redirects=False, headers={"Accept": "application/json"})
    except httpx.HTTPError:
        return None
    if r.status_code != 200 or len(r.content) > 15_000_000:
        return None
    try:
        return r.json()
    except ValueError:
        return None


def probe_company(client: httpx.Client, name: str, workday_sites: list[dict]) -> dict | None:
    """The company's public careers board, or None. Each hit is verified, never just 'the slug answered'."""
    key = company_key(name)
    for w in workday_sites:
        if company_key(str(w.get("company", ""))) == key:
            return {"ats": "workday", "board": str(w["tenant"]).lower(), "host": str(w["host"]).lower(),
                    "site": str(w["site"])}
    flat, dashed = key.replace(" ", ""), key.replace(" ", "-")
    for slug in dict.fromkeys((flat, dashed)):
        if not _SLUG.match(slug):
            continue
        gh = _get_json(client, f"https://boards-api.greenhouse.io/v1/boards/{slug}")
        if isinstance(gh, dict) and company_key(str(gh.get("name", ""))) == key:
            return {"ats": "greenhouse", "board": slug}
        if slug == flat:
            lv = _get_json(client, f"https://api.lever.co/v0/postings/{slug}?mode=json&limit=1")
            if isinstance(lv, list) and lv:
                return {"ats": "lever", "board": slug}
            ab = _get_json(client, f"https://api.ashbyhq.com/posting-api/job-board/{slug}")
            if isinstance(ab, dict) and ab.get("jobs"):
                return {"ats": "ashby", "board": slug}
    return None


def discover(session, cfg: dict, user_id: str, *, client: httpx.Client | None = None, today: date | None = None,
             sleep=time.sleep, dry_run: bool = False) -> dict:
    """Probe the most frequent LinkedIn/Naukri companies that have no careers-site verdict yet."""
    ccfg = (cfg.get("sources") or {}).get("careers") or {}
    today = today or date.today()  # noqa: DTZ011 (local date)
    since = today - timedelta(days=int(ccfg.get("lookback_days", 14)))
    counts = list(session.execute(
        select(JobRow.company, func.count()).where(JobRow.user_id == user_id, JobRow.source.in_(("linkedin", "naukri")),
                                                   JobRow.date_added >= since)
        .group_by(JobRow.company).order_by(func.count().desc())))
    known = {r.company_key: r for r in session.scalars(select(CareerSiteRow).where(CareerSiteRow.user_id == user_id))}
    configured = {company_key(str(b.get("company") or b.get("board") or b.get("tenant") or ""))
                  for b in ((cfg.get("sources") or {}).get("ats") or {}).get("boards") or []}
    stale = datetime.now(UTC).replace(tzinfo=None) - timedelta(days=30)
    todo, seen = [], set()
    for company, n in counts:
        key = company_key(company)
        if not key or key in seen or key in configured or n < int(ccfg.get("min_postings", 2)):
            continue
        seen.add(key)
        k = known.get(key)
        if k is not None and (k.status == "found" or k.checked_at > stale):
            continue
        todo.append((company, key))
    todo = todo[: int(ccfg.get("max_probes", 15))]
    from cortex.sources.ats import end_transaction
    end_transaction(session, dry_run)          # probing is slow network work: no open transaction meanwhile
    own = client is None
    client = client or httpx.Client()
    found = 0
    try:
        for i, (company, key) in enumerate(todo):
            if i:
                sleep(0.5)
            hit = probe_company(client, company, ccfg.get("workday_sites") or [])
            found += hit is not None
            if dry_run:
                continue
            row = known.get(key) or CareerSiteRow(user_id=user_id, company_key=key, company=company[:256])
            row.status, row.checked_at = ("found" if hit else "none"), datetime.now(UTC).replace(tzinfo=None)
            row.ats, row.board, row.host, row.site = ((hit or {}).get(k) for k in ("ats", "board", "host", "site"))
            if key not in known:
                session.add(row)
                known[key] = row
    finally:
        if own:
            client.close()
    if dry_run:
        session.rollback()
    else:
        session.commit()
    return {"probed": len(todo), "found": found}


def discovered_boards(session, user_id: str) -> list[dict]:
    """Found careers boards in the shape of config sources.ats.boards, for the daily fetch."""
    out = []
    for r in session.scalars(select(CareerSiteRow).where(CareerSiteRow.user_id == user_id,
                                                         CareerSiteRow.status == "found")):
        b = {"ats": r.ats, "company": r.company}
        b.update({"tenant": r.board, "host": r.host, "site": r.site} if r.ats == "workday" else {"board": r.board})
        out.append(b)
    return out


# ---------- 3. link LinkedIn/Naukri jobs to the same careers posting ----------

def _boards_by_company(session, cfg: dict, user_id: str) -> dict[str, tuple[str, str]]:
    m = {}
    for b in (((cfg.get("sources") or {}).get("ats") or {}).get("boards") or []) + discovered_boards(session, user_id):
        ats = str(b.get("ats", "")).lower()
        board = str(b.get("tenant") if ats == "workday" else b.get("board") or "").lower()
        key = company_key(str(b.get("company") or board))
        if key and board:
            m.setdefault(key, (ats, board))
    return m


def safe_careers_url(url: str) -> str:
    u = (url or "").strip()
    if not re.fullmatch(r"https://[A-Za-z0-9.-]+/\S*", u):
        return ""
    host = u.split("/")[2].lower()
    return u if any(host == h or (h.startswith(".") and host.endswith(h)) for h in _JOB_HOSTS) else ""


def link_careers(session, cfg: dict, user_id: str, *, min_match: float = 0.6) -> int:
    """For live LinkedIn/Naukri jobs whose company has a careers board, find the same posting on that board
    (rows already in `jobs`) and remember its URL. DB only, no web requests. Returns how many were linked."""
    boards = _boards_by_company(session, cfg, user_id)
    if not boards:
        return 0
    jobs = list(session.scalars(select(JobRow).where(JobRow.user_id == user_id,
                                                     JobRow.source.in_(("linkedin", "naukri")),
                                                     JobRow.status == "to_apply")))
    jobs = [j for j in jobs if company_key(j.company) in boards]
    if not jobs:
        return 0
    channels = {(r.source, r.external_id): r for r in session.scalars(
        select(JobChannelRow).where(JobChannelRow.user_id == user_id))}
    cache: dict[tuple[str, str], list[JobRow]] = {}
    linked = 0
    for j in jobs:
        ch = channels.get((j.source, j.external_id))
        if ch is not None and ch.careers_job_id:
            continue
        ats, board = boards[company_key(j.company)]
        if (ats, board) not in cache:
            cache[(ats, board)] = list(session.scalars(select(JobRow).where(
                JobRow.user_id == user_id, JobRow.source == ats, JobRow.external_id.startswith(f"{board}:"))))
        best, score = None, 0.0
        for r in cache[(ats, board)]:
            s = title_match(j.title, r.title)
            if s > score:
                best, score = r, s
        url = safe_careers_url(best.url) if best is not None else ""
        if best is None or score < min_match or not url:
            continue
        if ch is None:
            ch = channels[(j.source, j.external_id)] = JobChannelRow(user_id=user_id, source=j.source,
                                                                    external_id=j.external_id)
            session.add(ch)
        ch.careers_url, ch.careers_job_id = url, best.id
        linked += 1
    session.commit()
    return linked


# ---------- read side + 4. how he applied ----------

def channels_for(session, user_id: str, jobs: list[JobRow]) -> dict[int, dict]:
    """job id -> {"apply": 'company site' | 'Easy Apply' | None, "careers_url": str | None}."""
    if not jobs:
        return {}
    rows = {(r.source, r.external_id): r for r in session.scalars(
        select(JobChannelRow).where(JobChannelRow.user_id == user_id))}
    out = {}
    for j in jobs:
        ch = rows.get((j.source, j.external_id))
        if j.source in ("greenhouse", "lever", "ashby", "workday"):
            out[j.id] = {"apply": "company site", "careers_url": safe_careers_url(j.url) or None}
        elif ch is not None:
            apply = "company site" if ch.careers_url or ch.apply_type == "EXTERNAL" else \
                    "Easy Apply" if ch.apply_type == "EASY_APPLY" else None
            out[j.id] = {"apply": apply, "careers_url": ch.careers_url}
        else:
            out[j.id] = {"apply": None, "careers_url": None}
    return out


def set_applied_via(session, user_id: str, job: JobRow, via: str) -> None:
    if via not in VIA:
        raise ValueError(f"via must be one of {', '.join(VIA)}")
    _channel(session, user_id, job.source, job.external_id).applied_via = via
    session.commit()


def response_by_channel(session, user_id: str) -> list[tuple[str, int, int]]:
    """(channel, applied, responses) where responses = shortlisted / interview / offer. Jobs found on a careers
    board count as 'careers' unless he said otherwise; LinkedIn/Naukri jobs with no answer are 'unknown'."""
    applied = ("applied", "shortlisted", "interview", "offer", "rejected", "no_response")
    jobs = list(session.scalars(select(JobRow).where(JobRow.user_id == user_id, JobRow.status.in_(applied))))
    via = {(r.source, r.external_id): r.applied_via for r in session.scalars(
        select(JobChannelRow).where(JobChannelRow.user_id == user_id))}
    agg: dict[str, list[int]] = {}
    for j in jobs:
        v = via.get((j.source, j.external_id)) or ("careers" if j.source in ("greenhouse", "lever", "ashby", "workday")
                                                   else "unknown")
        a = agg.setdefault(v, [0, 0])
        a[0] += 1
        a[1] += j.status in ("shortlisted", "interview", "offer")
    return sorted(((k, a, r) for k, (a, r) in agg.items()), key=lambda x: -x[1])
