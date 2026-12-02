"""Email digest: a once-a-day summary sent to Surya's own Gmail. Output only.

Rules (AGENTS.md):
- Recipient is ALWAYS the sender (GMAIL_ADDRESS). There is no recipient parameter anywhere.
- Never resume content, never job descriptions. Per job (since 2026-12-02, Surya's request for more context):
  company/title, location, posting age, years asked, which of his resumes fits, local skill fit, and the
  scorer's own short reasons / red flags (LLM output about untrusted text: cleaned, links removed, capped).
- Links (option A, Surya 2026-12-02): ONLY his own dashboard (config digest.dashboard_url, https, fixed) plus
  `?job=<integer id>`. Never a posting URL or anything built from job text, so a hostile posting can't put a
  phishing link in front of him through CORTEX. No approve/act links (approval stays in the dashboard).
- Company/title are untrusted: control chars and newlines removed (no header/body injection), length-capped.
- Plain text. The SMTP password is read from .env at send time and never printed or logged.
"""
import re
import smtplib
import ssl
from dataclasses import dataclass, field
from datetime import date
from email.message import EmailMessage

from sqlalchemy import func, select

from cortex.agents.batch_score import latest_llm_scores
from cortex.agents.tracker import followups, report
from cortex.core.audit import AuditLog
from cortex.db.schema import ApplicationEventRow, DigestRunRow, JobRow, SkillFitRow
from cortex.review import pending_approvals, ready_to_apply

SMTP_HOST, SMTP_PORT = "smtp.gmail.com", 465
_CTRL = re.compile(r"[\x00-\x1f\x7f  ]+")
_URLISH = re.compile(r"(https?://|www\.)\S*", re.IGNORECASE)
TOP_BANDS = ("P0", "P1")


def safe(text: str | None, cap: int = 80) -> str:
    t = _URLISH.sub("[link removed]", _CTRL.sub(" ", text or "")).strip()
    return t if len(t) <= cap else t[: cap - 1] + "…"


RESUME_LABEL = {"data_engineer": "Data Engineer", "oracle_dba": "Oracle DBA", "ai_ml": "AI/ML"}
_TRACK_OF = {"data": "data_engineer", "database": "oracle_dba", "ai": "ai_ml"}


@dataclass
class DigestLine:
    job_id: int
    company: str
    title: str
    band: str
    score: int
    llm: bool
    location: str = ""
    posted: date | None = None
    yoe: str = ""
    resume: str = ""
    fit: int | None = None
    source: str = ""
    reasons: list[str] = field(default_factory=list)
    red_flags: list[str] = field(default_factory=list)
    apply: str = ""          # 'company site' | 'Easy Apply' | 'company site (direct link in dashboard)'


def dashboard_url(cfg: dict | None) -> str:
    """His own dashboard, from config only (never from job data); https only, else no link at all."""
    u = str(((cfg or {}).get("digest") or {}).get("dashboard_url") or "").strip().rstrip("/")
    return u if re.fullmatch(r"https://[a-z0-9.-]+(:\d+)?", u, re.IGNORECASE) else ""


def _resume_for(r: JobRow) -> str:
    from cortex.core.skillfit import TRACK_FOR_DOMAIN, classify_job
    dom = classify_job(r.title or "", r.description or "")
    return RESUME_LABEL.get(TRACK_FOR_DOMAIN.get(dom) if dom else _TRACK_OF.get(r.track or "", ""), "")


def _yoe(r: JobRow) -> str:
    if r.min_yoe is not None and r.max_yoe is not None and r.max_yoe != r.min_yoe:
        return f"{r.min_yoe}-{r.max_yoe} yrs"
    if r.min_yoe is not None:
        return f"{r.min_yoe}+ yrs"
    return ""


@dataclass
class Digest:
    day: date
    new_total: int = 0
    new_by_band: dict[str, int] = field(default_factory=dict)
    new_top: list[DigestLine] = field(default_factory=list)
    new_flagged: int = 0          # injection-flagged: manual review in the dashboard
    new_gated: int = 0
    pending: list[tuple[str, str]] = field(default_factory=list)       # (company, title) awaiting approval
    ready: list[tuple[str, str]] = field(default_factory=list)         # approved, not applied yet
    followups: list[tuple[int, str, str, int]] = field(default_factory=list)   # id, company, title, days quiet
    applied_total: int = 0
    response_rate: float | None = None
    notes: list[str] = field(default_factory=list)   # pipeline status lines from `cortex daily`
    replies: list[tuple[str, str]] = field(default_factory=list)   # (company or sender domain, subject) not done
    moves: list[tuple[int, str, str, str]] = field(default_factory=list)   # id, company, title, new status
    by_source: dict[str, int] = field(default_factory=dict)
    dashboard: str = ""
    max_job_id: int = 0

    @property
    def empty(self) -> bool:
        failed = any("FAILED" in n or "failed:" in n for n in self.notes)   # a broken pipeline is news
        return not (self.new_total or self.pending or self.ready or self.followups or failed)


def last_watermark(session, user_id: str) -> int:
    return session.scalar(select(func.max(DigestRunRow.max_job_id)).where(DigestRunRow.user_id == user_id)) or 0


def build_digest(session, user_id: str, today: date, *, top_n: int = 30, followup_days: int = 7,
                 stale_days: int = 30, notes: list[str] | None = None, dashboard: str = "") -> Digest:
    since = last_watermark(session, user_id)
    d = Digest(day=today, notes=list(notes or []), dashboard=dashboard)
    d.max_job_id = session.scalar(select(func.max(JobRow.id)).where(JobRow.user_id == user_id)) or since
    new = list(session.scalars(select(JobRow).where(JobRow.user_id == user_id, JobRow.id > since,
                                                    JobRow.dup_of_id.is_(None), JobRow.status == "to_apply")))
    d.new_gated = sum(1 for r in new if r.gate_reason)
    d.new_flagged = sum(1 for r in new if r.sanitizer_flags and not r.gate_reason)
    live = [r for r in new if not r.gate_reason and not r.sanitizer_flags]
    llm = latest_llm_scores(session, user_id, [r.id for r in live])
    fits = {f.job_id: f.score for f in session.scalars(select(SkillFitRow).where(
        SkillFitRow.user_id == user_id, SkillFitRow.job_id.in_([r.id for r in live])))} if live else {}
    from cortex.sources.careers import channels_for
    chans = channels_for(session, user_id, live)
    lines = []
    for r in live:
        o = llm.get(r.id)
        c = chans.get(r.id) or {}
        apply = ("company site (direct link in dashboard)" if c.get("careers_url") and r.source in ("linkedin", "naukri")
                 else c.get("apply") or "")
        is_llm = o is not None and o.source == "llm"
        lines.append(DigestLine(r.id, safe(r.company, 40), safe(r.title), o.band if o else r.band,
                                o.score if o else r.score, o is not None,
                                location=safe(r.location, 50), posted=r.posted or r.date_added, yoe=_yoe(r),
                                resume=_resume_for(r), fit=fits.get(r.id), source=safe(r.source, 20),
                                reasons=[safe(x, 140) for x in (o.reasons if is_llm else [])[:3]],
                                red_flags=[safe(x, 120) for x in (o.red_flags if is_llm else [])[:2]],
                                apply=apply))
        d.by_source[safe(r.source, 20)] = d.by_source.get(safe(r.source, 20), 0) + 1
    d.new_total = len(live)
    for ln in lines:
        d.new_by_band[ln.band] = d.new_by_band.get(ln.band, 0) + 1
    d.new_top = sorted(lines, key=lambda x: (-x.score, -x.job_id))[:top_n]
    d.pending = [(safe(p["company"], 40), safe(p["role"])) for p in pending_approvals(session, user_id)]
    d.ready = [(safe(p["company"], 40), safe(p["role"])) for p in ready_to_apply(session, user_id)]
    d.followups = [(f["job_id"], safe(f["company"], 40), safe(f["role"]), f["days_quiet"])
                   for f in followups(session, user_id, today, followup_days, stale_days)]
    last_sent = session.scalar(select(func.max(DigestRunRow.sent_at)).where(DigestRunRow.user_id == user_id))
    if last_sent is not None:
        ev = list(session.execute(select(ApplicationEventRow.job_id, ApplicationEventRow.status, JobRow.company,
                                         JobRow.title)
                                  .join(JobRow, JobRow.id == ApplicationEventRow.job_id)
                                  .where(ApplicationEventRow.user_id == user_id, ApplicationEventRow.at > last_sent)
                                  .order_by(ApplicationEventRow.id)))
        d.moves = [(jid, safe(c, 40), safe(t), st) for jid, st, c, t in ev]
    rep = report(session, user_id, today)
    d.applied_total, d.response_rate = rep.applied_total, rep.response_rate
    from cortex.notify.reply_alert import open_replies
    d.replies = [(safe(r.company or r.sender_domain, 40), safe(r.subject, 100)) for r in open_replies(session, user_id)]
    return d


def subject(d: Digest) -> str:
    top = sum(v for k, v in d.new_by_band.items() if k in TOP_BANDS)
    reply = f"{len(d.replies)} WAITING FOR YOUR REPLY, " if d.replies else ""
    return f"CORTEX {d.day.isoformat()}: {reply}{d.new_total} new ({top} P0/P1), {len(d.followups)} follow-ups"


def _age(posted: date | None, today: date) -> str:
    if posted is None:
        return ""
    n = (today - posted).days
    return "posted today" if n <= 0 else f"posted {n} day{'s' if n != 1 else ''} ago"


def _job_block(ln: DigestLine, d: Digest) -> list[str]:
    out = [f"  [{ln.band} {ln.score}{'' if ln.llm else ' rules'}] #{ln.job_id} {ln.company} | {ln.title}"]
    meta = [x for x in (ln.location, _age(ln.posted, d.day), f"asks {ln.yoe}" if ln.yoe else "", ln.source) if x]
    if meta:
        out.append("      " + " · ".join(meta))
    send_ = [f"send: {ln.resume} resume" if ln.resume else "", f"skill fit {ln.fit}%" if ln.fit is not None else "",
             f"apply: {ln.apply}" if ln.apply else ""]
    if any(send_):
        out.append("      " + " · ".join(x for x in send_ if x))
    if ln.reasons:
        out.append("      why: " + "; ".join(ln.reasons))
    if ln.red_flags:
        out.append("      watch out: " + "; ".join(ln.red_flags))
    if d.dashboard:
        out.append(f"      open: {d.dashboard}/?job={int(ln.job_id)}")
    return out


def render(d: Digest) -> str:
    out = [f"CORTEX daily digest, {d.day.isoformat()}"]
    if d.dashboard:
        out.append(f"Dashboard: {d.dashboard}")
    out.append("")
    if d.replies:
        out += [f"WAITING FOR YOUR REPLY: {len(d.replies)} (answer in Gmail, then mark Done in the dashboard)"]
        out += [f"  {w} | {s}" for w, s in d.replies[:15]] + [""]
    if d.moves:
        out += [f"APPLICATION UPDATES since the last digest: {len(d.moves)}"]
        out += [f"  #{i} {c} | {t} -> {st}" for i, c, t, st in d.moves[:20]] + [""]
    bands = "  ".join(f"{b}={d.new_by_band.get(b, 0)}" for b in ("P0", "P1", "P2", "P3"))
    src = ", ".join(f"{k} {v}" for k, v in sorted(d.by_source.items()))
    out.append(f"NEW JOBS: {d.new_total}  ({bands})" + (f"  from {src}" if src else ""))
    if d.new_gated or d.new_flagged:
        out.append(f"  also {d.new_gated} gated out, {d.new_flagged} flagged for manual review (dashboard)")
    for ln in d.new_top:
        out += _job_block(ln, d) + [""]
    if d.new_total > len(d.new_top):
        out.append(f"  ... {d.new_total - len(d.new_top)} more in the dashboard")
    if d.pending:
        out += ["", f"WAITING FOR YOUR APPROVAL (dashboard): {len(d.pending)}"]
        out += [f"  {c} | {t}" for c, t in d.pending[:10]]
    if d.ready:
        out += ["", f"APPROVED, NOT APPLIED YET: {len(d.ready)}"]
        out += [f"  {c} | {t}" for c, t in d.ready[:10]]
    if d.followups:
        out += ["", f"FOLLOW-UPS DUE: {len(d.followups)} (no reply since you applied)"]
        out += [f"  {q} days quiet  #{i} {c} | {t}" for i, c, t, q in d.followups[:20]]
    rate = f"{d.response_rate:.0%}" if d.response_rate is not None else "n/a"
    out += ["", f"Applications so far: {d.applied_total}, response rate {rate}"]
    if d.notes:
        out += ["", "PIPELINE:"] + [f"  {safe(n, 200)}" for n in d.notes]
    out += ["", "Scores: P0 >= 85, P1 78-84, P2 70-77, P3 < 70. 'rules' = not LLM-scored yet.",
            "The only links here go to your own dashboard. CORTEX never applies for you."]
    return "\n".join(out) + "\n"


class DigestError(RuntimeError):
    pass


def send(d: Digest, *, address: str | None, password: str | None, smtp_factory=None) -> None:
    """Send the digest to `address` FROM `address`. Raises DigestError with a message that never
    contains the password."""
    send_text(subject(d), render(d), address=address, password=password, smtp_factory=smtp_factory)


def send_text(subject_line: str, body: str, *, address: str | None, password: str | None, smtp_factory=None) -> None:
    """Plain-text email to `address` FROM `address` (the only recipient CORTEX ever has)."""
    if not address or not password:
        raise DigestError("GMAIL_ADDRESS / GMAIL_APP_PASSWORD missing in .env")
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", address):
        raise DigestError("GMAIL_ADDRESS doesn't look like an email address")
    msg = EmailMessage()
    msg["From"] = msg["To"] = address
    msg["Subject"] = subject_line
    msg.set_content(body)
    factory = smtp_factory or (lambda: smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT, context=ssl.create_default_context(),
                                                        timeout=30))
    try:
        with factory() as s:
            s.login(address, password)
            s.send_message(msg, from_addr=address, to_addrs=[address])
    except smtplib.SMTPAuthenticationError:
        raise DigestError("Gmail rejected the login: check GMAIL_APP_PASSWORD (an App Password, not your "
                          "Google password; needs 2-step verification)") from None
    except (smtplib.SMTPException, OSError) as e:
        raise DigestError(f"sending failed: {type(e).__name__}") from None


def run_digest(session, user_id: str, today: date, *, cfg: dict, address: str | None, password: str | None,
               dry_run: bool = False, notes: list[str] | None = None, audit: AuditLog | None = None,
               smtp_factory=None) -> tuple[Digest, str]:
    """Build, then send (unless dry_run or nothing to say). Returns (digest, what happened)."""
    dcfg, tcfg = cfg.get("digest", {}), cfg.get("tracker", {})
    d = build_digest(session, user_id, today, top_n=dcfg.get("top_n", 30), dashboard=dashboard_url(cfg),
                     followup_days=tcfg.get("followup_days", 7), stale_days=tcfg.get("stale_days", 30), notes=notes)
    if dry_run:
        return d, "dry run: not sent"
    if d.empty and not dcfg.get("send_when_empty", False):
        return d, "nothing new: not sent"
    send(d, address=address, password=password, smtp_factory=smtp_factory)
    session.add(DigestRunRow(user_id=user_id, max_job_id=d.max_job_id, new_jobs=d.new_total))
    session.commit()
    if audit:
        audit.log("digest", "sent", user_id=user_id, new_jobs=d.new_total, followups=len(d.followups),
                  pending=len(d.pending))
    return d, "sent"
