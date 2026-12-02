"""SQLAlchemy schema. user_id on every table from day one (future multi-user)."""
from datetime import UTC, date, datetime

from sqlalchemy import (
    Date,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker


class Base(DeclarativeBase):
    pass


class JobRow(Base):
    __tablename__ = "jobs"
    __table_args__ = (UniqueConstraint("user_id", "source", "external_id"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True)
    source: Mapped[str] = mapped_column(String(32))
    external_id: Mapped[str] = mapped_column(String(128))
    batch: Mapped[str | None] = mapped_column(String(64))
    # identity
    company: Mapped[str] = mapped_column(String(256))
    title: Mapped[str] = mapped_column(String(256))
    url: Mapped[str] = mapped_column(Text, default="")
    location: Mapped[str] = mapped_column(String(256), default="")
    work_model: Mapped[str | None] = mapped_column(String(64))
    comp: Mapped[str | None] = mapped_column(String(128))
    posted: Mapped[date | None] = mapped_column(Date)
    date_added: Mapped[date | None] = mapped_column(Date)
    # requirements
    exp_raw: Mapped[str | None] = mapped_column(String(128))
    min_yoe: Mapped[int | None] = mapped_column(Integer)
    max_yoe: Mapped[int | None] = mapped_column(Integer)
    stack_fit: Mapped[str | None] = mapped_column(String(128))
    resume_version: Mapped[str | None] = mapped_column(String(64))
    # SYNAPSE's own verdict (kept for evaluation; never overwritten)
    track_raw: Mapped[str | None] = mapped_column(String(32))
    synapse_score: Mapped[int | None] = mapped_column(Integer)
    synapse_priority: Mapped[str | None] = mapped_column(String(4))
    # CORTEX deterministic verdict
    track: Mapped[str | None] = mapped_column(String(16))
    score: Mapped[int | None] = mapped_column(Integer)
    band: Mapped[str | None] = mapped_column(String(2))
    score_reasons: Mapped[str | None] = mapped_column(Text)   # JSON list
    gate_reason: Mapped[str | None] = mapped_column(Text)
    sanitizer_flags: Mapped[str | None] = mapped_column(Text)  # JSON list; flagged => manual review
    dup_of_id: Mapped[int | None] = mapped_column(Integer, index=True)
    # lifecycle (tracker)
    status: Mapped[str] = mapped_column(String(24), default="to_apply", index=True)
    status_raw: Mapped[str | None] = mapped_column(String(64))
    applied_date: Mapped[date | None] = mapped_column(Date)
    oa: Mapped[str | None] = mapped_column(String(64))
    interview: Mapped[str | None] = mapped_column(String(64))
    hr: Mapped[str | None] = mapped_column(String(64))
    offer: Mapped[str | None] = mapped_column(String(64))
    followup_date: Mapped[str | None] = mapped_column(String(32))
    notes: Mapped[str | None] = mapped_column(Text)
    description: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(UTC))
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(UTC), onupdate=lambda: datetime.now(UTC))


class ApprovalRow(Base):
    __tablename__ = "approvals"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True)
    job_id: Mapped[int] = mapped_column(Integer, index=True)
    decision: Mapped[str] = mapped_column(String(12))  # approved | rejected
    decided_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(UTC))


class SkipRow(Base):
    """Explicit "not applying" decisions from the review UI: the negative labels for eval."""
    __tablename__ = "skips"
    __table_args__ = (UniqueConstraint("user_id", "job_id"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True)
    job_id: Mapped[int] = mapped_column(Integer, index=True)
    decided_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(UTC))


class LLMScoreCacheRow(Base):
    """Validated LLM scores, keyed by job + provider + prompt hash, so eval reruns make no calls.
    Stores only the parsed result (no prompt, no job text). Failures are never cached."""
    __tablename__ = "llm_score_cache"
    __table_args__ = (UniqueConstraint("user_id", "job_id", "provider", "prompt_sha256"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True)
    job_id: Mapped[int] = mapped_column(Integer, index=True)
    provider: Mapped[str] = mapped_column(String(32))
    prompt_sha256: Mapped[str] = mapped_column(String(64))
    result_json: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(UTC))


class TailoredResumeRow(Base):
    """One tailoring run per row (one LangGraph thread). The dashboard reads pending rows from here;
    the graph's own state lives in the LangGraph checkpointer, keyed by thread_id."""
    __tablename__ = "tailored_resumes"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True)
    job_id: Mapped[int] = mapped_column(Integer, index=True)
    thread_id: Mapped[str] = mapped_column(String(128), unique=True)
    # manual_review | guard_rejected | pending_approval | approved | rejected
    status: Mapped[str] = mapped_column(String(24), index=True)
    resume_json: Mapped[str | None] = mapped_column(Text)
    violations_json: Mapped[str | None] = mapped_column(Text)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    note: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(UTC))
    decided_at: Mapped[datetime | None] = mapped_column(DateTime)


class ApplicationEventRow(Base):
    """Append-only history of what happened to an application (tracker agent). New table: no migration."""
    __tablename__ = "application_events"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True)
    job_id: Mapped[int] = mapped_column(Integer, index=True)
    status: Mapped[str] = mapped_column(String(24))
    note: Mapped[str | None] = mapped_column(String(300))
    at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(UTC))


class PacketRow(Base):
    """Where the packet for an approved run was written (resume.pdf + job.md). New table, so existing
    databases pick it up via create_all without a migration."""
    __tablename__ = "packets"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True)
    job_id: Mapped[int] = mapped_column(Integer, index=True)
    thread_id: Mapped[str] = mapped_column(String(128), unique=True)
    path: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(UTC))


class DailyRunRow(Base):
    """One row per finished `cortex daily` (not dry runs). `day` is the local calendar day (config
    daily.timezone): the --once-per-day guard reads it so extra schedule slots skip once the day is done.
    New table: no migration."""
    __tablename__ = "daily_runs"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True)
    day: Mapped[date] = mapped_column(Date, index=True)
    finished_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(UTC))
    ok: Mapped[int] = mapped_column(Integer, default=1)                 # 1 = every step succeeded
    failed_steps: Mapped[str | None] = mapped_column(String(200))


class DigestRunRow(Base):
    """One row per digest actually sent. max_job_id is the watermark: the next digest's "new jobs" are the
    ones above it. Counts only, no job text. New table: no migration."""
    __tablename__ = "digest_runs"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True)
    sent_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(UTC))
    max_job_id: Mapped[int] = mapped_column(Integer, default=0)
    new_jobs: Mapped[int] = mapped_column(Integer, default=0)


class JobCheckRow(Base):
    """Last open/closed check per job (cortex check-open), so a small daily budget rotates through the queue
    instead of re-checking the same jobs. One row per job, overwritten. New table: no migration."""
    __tablename__ = "job_checks"
    __table_args__ = (UniqueConstraint("user_id", "job_id"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True)
    job_id: Mapped[int] = mapped_column(Integer, index=True)
    verdict: Mapped[str] = mapped_column(String(16))
    checked_at: Mapped[date] = mapped_column(Date)


class SkillFitRow(Base):
    """Local skill-fit per job (core/skillfit.py): share of the job's tech terms his resume covers. Computed on
    his Mac, no LLM. score is None when the job text names too few terms (e.g. sheet rows with no description).
    One row per job, recomputed when the job text changes (text_sha). New table: no migration."""
    __tablename__ = "skill_fits"
    __table_args__ = (UniqueConstraint("user_id", "job_id"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True)
    job_id: Mapped[int] = mapped_column(Integer, index=True)
    score: Mapped[int | None] = mapped_column(Integer)
    matched: Mapped[str] = mapped_column(Text, default="[]")   # JSON list of term names
    missing: Mapped[str] = mapped_column(Text, default="[]")
    text_sha: Mapped[str] = mapped_column(String(64))


class JobChannelRow(Base):
    """How a job can be / was applied to (2026-12-02: Surya's one careers-site application got an HR callback in
    hours; 120+ via LinkedIn/Naukri got ~none). Keyed by (source, external_id) like the jobs themselves, so the
    LinkedIn importer can write it without the job id. apply_type: LinkedIn's EXTERNAL (company site) or
    EASY_APPLY; careers_url: the same posting on the company's own careers site (found by matching titles
    against that company's board, already fetched into `jobs`); applied_via: what Surya reports. New table."""
    __tablename__ = "job_channels"
    __table_args__ = (UniqueConstraint("user_id", "source", "external_id"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True)
    source: Mapped[str] = mapped_column(String(32))
    external_id: Mapped[str] = mapped_column(String(128))
    apply_type: Mapped[str | None] = mapped_column(String(16))
    careers_url: Mapped[str | None] = mapped_column(Text)
    careers_job_id: Mapped[int | None] = mapped_column(Integer)      # the matching jobs row from the careers board
    applied_via: Mapped[str | None] = mapped_column(String(16))      # careers | easy_apply | referral | recruiter | other


class CareerSiteRow(Base):
    """A company's own careers system, found automatically (Greenhouse / Lever / Ashby board probe, verified)
    or from the curated Workday list. status found | none; 'none' is re-checked after 30 days. New table."""
    __tablename__ = "career_sites"
    __table_args__ = (UniqueConstraint("user_id", "company_key"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True)
    company_key: Mapped[str] = mapped_column(String(120))
    company: Mapped[str] = mapped_column(String(256))
    status: Mapped[str] = mapped_column(String(8))
    ats: Mapped[str | None] = mapped_column(String(16))
    board: Mapped[str | None] = mapped_column(String(64))            # slug, or Workday tenant
    host: Mapped[str | None] = mapped_column(String(8))              # Workday wdN
    site: Mapped[str | None] = mapped_column(String(80))             # Workday site
    checked_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(UTC))


class ReplyAlertRow(Base):
    """An email that waits on Surya's reply (recruiter outreach, availability / CTC / notice-period questions,
    assessment invites), found by the Gmail scan (2026-11-24: an opportunity was lost to an unanswered email).
    Stored: subject (<=120) and the sender's DOMAIN only (never the address, never the body), the phrase that
    matched, and when he was alerted / marked it done. New table: no migration."""
    __tablename__ = "reply_alerts"
    __table_args__ = (UniqueConstraint("user_id", "message_id"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True)
    message_id: Mapped[str] = mapped_column(String(64))
    found_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(UTC))
    sender_domain: Mapped[str] = mapped_column(String(100))
    subject: Mapped[str] = mapped_column(String(120))
    cue: Mapped[str] = mapped_column(String(60))
    company: Mapped[str | None] = mapped_column(String(120))       # when it names a company he applied to
    alerted_at: Mapped[datetime | None] = mapped_column(DateTime)
    done_at: Mapped[datetime | None] = mapped_column(DateTime)


class InboxFindingRow(Base):
    """One row per Gmail message the inbox watcher has looked at, so it is never read or applied twice.
    Never the body or the sender address; subject truncated, kept for the CLI/dashboard only. New table."""
    __tablename__ = "inbox_findings"
    __table_args__ = (UniqueConstraint("user_id", "message_id"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True)
    message_id: Mapped[str] = mapped_column(String(64))
    verdict: Mapped[str | None] = mapped_column(String(16))       # rejected | shortlisted | interview | None
    job_ids: Mapped[str | None] = mapped_column(Text)              # JSON list
    auto: Mapped[bool] = mapped_column(default=False)
    applied: Mapped[bool] = mapped_column(default=False)
    subject: Mapped[str | None] = mapped_column(String(120))
    found_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(UTC))


class AuditRow(Base):
    """Hash-chained audit log in the shared database (Postgres: every device appends to one chain).
    Same record + hash as the file log, so a file log copied in verifies unchanged. Append-only by code:
    nothing in CORTEX updates or deletes these rows."""
    __tablename__ = "audit_log"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    ts: Mapped[float] = mapped_column(Float)
    actor: Mapped[str] = mapped_column(String(64))
    action: Mapped[str] = mapped_column(String(64))
    details: Mapped[str] = mapped_column(Text)           # JSON
    prev: Mapped[str] = mapped_column(String(64))
    hash: Mapped[str] = mapped_column(String(64), unique=True)


def db_url(url: str) -> str:
    """Normalize a database URL. Neon/Heroku-style postgres:// and plain postgresql:// use the psycopg 3
    driver (the `[postgres]` extra); sqlite URLs pass through unchanged."""
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix):]
    return url


def is_postgres(url: str) -> bool:
    return db_url(url).startswith("postgresql")


_ENGINES: dict[str, object] = {}


def get_engine(url: str = "sqlite:///data/cortex.db"):
    """One engine per URL per process. Postgres (Neon) closes idle connections, so the pool pings before use
    and recycles after 5 minutes."""
    url = db_url(url)
    if url not in _ENGINES:
        # hide_parameters: a Postgres error message never carries row values (job text, notes) into a log
        kw = {"pool_pre_ping": True, "pool_recycle": 300, "hide_parameters": True} if is_postgres(url) else {}
        engine = create_engine(url, **kw)
        Base.metadata.create_all(engine)
        _ENGINES[url] = engine
    return _ENGINES[url]


def get_session(url: str = "sqlite:///data/cortex.db"):
    return sessionmaker(get_engine(url))()
