"""cortex import <csv...> | stats | compare | eval | tailor <job_id> | packet <job_id> | llm-check | bench"""
import argparse
import os
import statistics
import sys

from sqlalchemy import func, select

from cortex.core.audit import AuditLog
from cortex.core.config import load_config
from cortex.core.secrets import get_secret
from cortex.db.schema import JobRow, get_session
from cortex.sources.synapse_import import import_files


def _db_url() -> str:
    return get_secret("CORTEX_DB_URL", required=False) or "sqlite:///data/cortex.db"


def _session():
    return get_session(_db_url())


def _checkpointer():
    from cortex.graph import checkpoint_target, open_checkpointer
    return open_checkpointer(checkpoint_target(_db_url()))


def cmd_migrate_db(a, uid):
    """Copy the local SQLite data + audit file into the shared database (Neon). Dry run unless --yes."""
    from cortex.db.migrate import MigrateError, copy_database
    from cortex.db.schema import is_postgres
    dst = a.to or get_secret("CORTEX_DB_URL", required=False)
    if not dst or not is_postgres(dst):
        raise SystemExit("set CORTEX_DB_URL in .env to your Neon (Postgres) URL first")   # never echo the URL
    try:
        r = copy_database(a.source, dst, audit_file=a.audit, dry_run=not a.yes)
    except MigrateError as e:
        raise SystemExit(f"not copied: {e}") from None
    for t, n in r.counts.items():
        print(f"  {t:22} {n:>6}" + (f"  -> {r.copied.get(t)}" if r.done else ""))
    if r.pending_threads:
        print(f"  waiting for approval (decide before switching, else re-tailor): jobs {r.pending_threads}")
    if not r.done:
        print("dry run: nothing copied. Re-run with --yes to copy.")
    else:
        print(f"audit records copied + verified: {r.audit_records}")
        print("COPY OK: row counts match" if r.ok else "COUNT MISMATCH: do not switch, tell Claude")
        if not r.ok:
            raise SystemExit(1)


def cmd_import(a, uid):
    s = import_files(a.files, _session(), load_config(a.config), uid, AuditLog())
    print(f"read={s.rows_read} inserted={s.inserted} updated={s.updated} blank={s.skipped_blank} "
          f"gated={s.gated} flagged={s.flagged} possible_dups={s.duplicates}")


def cmd_fetch(a, uid):
    """Pull postings from the public ATS boards in config.yaml (sources.ats.boards)."""
    from cortex.sources.ats import fetch_all
    cfg = load_config(a.config)
    if not (cfg.get("sources") or {}).get("ats", {}).get("boards"):
        raise SystemExit("no boards configured: add them under sources.ats.boards in config.yaml")
    res = fetch_all(_session(), cfg, uid, audit=AuditLog(), only=a.board, dry_run=a.dry_run, ats_only=a.ats)
    if a.ats and not res:
        raise SystemExit(f"no {a.ats} boards in sources.ats.boards")
    if a.board and not res:
        raise SystemExit(f"{a.board!r} is not in sources.ats.boards (format ats:board, e.g. greenhouse:databricks)")
    for r in res:
        head = f"{r.ats}:{r.board} ({r.company})"
        if r.error:
            print(f"{head}: ERROR {r.error}")
            continue
        print(f"{head}: fetched={r.fetched} relevant={r.kept} new={r.inserted} updated={r.updated} "
              f"closed={r.closed} gated={r.gated} flagged={r.flagged}")
        for t, loc, band in r.new_jobs[:10]:
            print(f"    + [{band}] {t} | {loc}")
    total = sum(r.inserted for r in res)
    print(f"{total} new jobs" + (" (dry run: nothing saved)" if a.dry_run else "; review them in the dashboard"))


def cmd_pull(a, uid):
    """Read SYNAPSE's recent Apify datasets (LinkedIn/Naukri). Read only: never starts an actor run."""
    from cortex.sources.apify import ApifyError, pull_all
    cfg = load_config(a.config)
    try:
        res = pull_all(_session(), cfg, uid, audit=AuditLog(), dry_run=a.dry_run)
    except ApifyError as e:
        raise SystemExit(f"not pulled: {e}") from None
    for r in res:
        if r.error:
            print(f"{r.actor}: ERROR {r.error}")
            continue
        print(f"{r.actor}: datasets={r.datasets} items={r.items} relevant={r.kept} new={r.inserted} "
              f"updated={r.updated} enriched_sheet_rows={r.enriched} gated={r.gated} flagged={r.flagged}")
        for c, t, loc, band in r.new_jobs[:10]:
            print(f"    + [{band}] {c} | {t} | {loc}")
    total = sum(r.inserted for r in res)
    print(f"{total} new jobs" + (" (dry run: nothing saved)" if a.dry_run else ""))


def cmd_check_open(a, uid):
    """Check whether recent to_apply LinkedIn jobs are still open (public no-login page; opt-in, rate-limited)."""
    from cortex.sources.linkedin_status import check_open
    cfg = load_config(a.config)
    try:
        r = check_open(_session(), cfg, uid, dry_run=a.dry_run, limit=a.limit, audit=AuditLog())
    except PermissionError as e:
        raise SystemExit(str(e)) from None
    print(f"candidates={r.candidates} checked={r.checked} open={r.open} closed={r.closed} unclear={r.unknown}")
    for i, c, t in r.closed_jobs[:20]:
        print(f"  closed: [{i}] {c} | {t}")
    if r.stopped:
        print(f"STOPPED: {r.stopped}")
    print("dry run: nothing changed" if a.dry_run else f"{r.closed} marked not_accepting")


def cmd_sync(a, uid):
    """Two-way sync with the Google Sheet tracker: read every row, write back ONLY Status cells CORTEX knows better."""
    from cortex.sources.sheets_sync import SheetsError, client_from_config, sync
    cfg = load_config(a.config)
    try:
        r = sync(_session(), cfg, uid, client_from_config(cfg), dry_run=a.dry_run, audit=AuditLog())
    except SheetsError as e:
        raise SystemExit(f"sync failed: {e}") from None
    s = r.read
    print(f"sheet -> CORTEX: rows={s.rows_read} new={s.inserted} updated={s.updated} gated={s.gated} "
          f"flagged={s.flagged} possible_dups={s.duplicates}")
    print(f"CORTEX -> sheet: {len(r.to_write)} Status cells to update")
    for cell, company, title, label in r.to_write[:25]:
        print(f"    {cell:<6} {company} | {title}  ->  {label}")
    print("dry run: nothing written to the sheet or the database" if a.dry_run else f"{r.written} cells written")


def cmd_gmail_auth(a, uid):
    """One-time browser sign-in so CORTEX can READ (only) your Gmail."""
    from cortex.sources.gmail_inbox import GmailError, authorize
    gc = load_config(a.config).get("gmail") or {}
    try:
        authorize(gc.get("client_file", "gmail-oauth-client.json"), gc.get("token_file", "gmail-token.json"))
    except GmailError as e:
        raise SystemExit(f"not authorized: {e}") from None
    print("Gmail read-only access saved. Test it: cortex inbox --dry-run")


def cmd_reply_check(a, uid):
    """Gmail scan + an immediate alert email for anything waiting on your reply (runs every 2 h in the cloud)."""
    from cortex.notify.digest import DigestError
    from cortex.notify.reply_alert import close_replied, open_replies, send_new_alerts
    from cortex.sources.gmail_inbox import GmailError, client_from_config, scan
    cfg, audit, ses = load_config(a.config), AuditLog(), _session()
    try:
        client = client_from_config(cfg)
        r = scan(ses, cfg, uid, client, dry_run=a.dry_run, audit=audit)
        replied = close_replied(ses, uid, client, dry_run=a.dry_run)   # before alerting: no alert for answered mail
    except GmailError as e:
        raise SystemExit(f"reply check failed: {e}") from None
    try:
        n = send_new_alerts(ses, uid, address=get_secret("GMAIL_ADDRESS", required=False),
                            password=get_secret("GMAIL_APP_PASSWORD", required=False), dry_run=a.dry_run)
    except DigestError as e:
        raise SystemExit(f"alert not sent: {e}") from None
    waiting = len(open_replies(ses, uid))
    print(f"emails checked: {r.scanned}, new needing a reply: {len(r.reply_needed)}, "
          f"{'would alert' if a.dry_run else 'alerted'}: {n}, closed (you replied): {replied}, "
          f"still waiting: {waiting}")
    if not _public_log():
        for dom, subj, cue in r.reply_needed:
            print(f"  {dom} | {subj}  ({cue})")


def cmd_inbox(a, uid):
    """Look for rejection / interview emails for your applications; record the unambiguous ones."""
    from cortex.sources.gmail_inbox import GmailError, client_from_config, scan
    cfg = load_config(a.config)
    try:
        r = scan(_session(), cfg, uid, client_from_config(cfg), dry_run=a.dry_run, audit=AuditLog(),
                 days=a.days)
    except GmailError as e:
        raise SystemExit(f"inbox check failed: {e}") from None
    print(f"emails checked: {r.scanned}" + (f" ({r.skipped} slow to download: retried next run)" if r.skipped else ""))
    if r.capped:
        print("  WARNING: hit gmail.max_messages; older mail in the window was not read")
    for jid, verdict, company, title in r.applied:
        print(f"  {'would mark' if a.dry_run else 'marked'} {verdict}: [{jid}] {company} | {title}"
              + ("" if a.dry_run else f"   (undo: cortex undo {jid})"))
    for verdict, companies, why in r.to_check:
        print(f"  check yourself: possible {verdict} from {companies} ({why})")
    if a.dry_run:
        print("dry run: nothing recorded")


def cmd_stats(a, uid):
    ses = _session()
    for label, col in (("status", JobRow.status), ("track", JobRow.track), ("cortex band", JobRow.band)):
        print(f"-- {label}")
        for k, n in ses.execute(select(col, func.count()).where(JobRow.user_id == uid).group_by(col)):
            print(f"   {k}: {n}")


def cmd_compare(a, uid):
    """CORTEX deterministic score vs SYNAPSE's stored Match: the first eval-harness metric."""
    rows = _session().scalars(select(JobRow).where(
        JobRow.user_id == uid, JobRow.synapse_score.is_not(None), JobRow.score.is_not(None))).all()
    if len(rows) < 3:
        print("not enough rows to compare")
        return
    syn = [r.synapse_score for r in rows]
    cor = [r.score for r in rows]
    diffs = [c - s for c, s in zip(cor, syn)]
    try:
        r = statistics.correlation(syn, cor)
    except statistics.StatisticsError:
        r = float("nan")
    agree = sum(1 for x in rows if x.band == x.synapse_priority) / len(rows)
    print(f"n={len(rows)}  MAE={statistics.mean(abs(d) for d in diffs):.1f}  "
          f"mean(cortex-synapse)={statistics.mean(diffs):+.1f}  pearson_r={r:.2f}  band_agreement={agree:.0%}")
    for x in sorted(rows, key=lambda x: -abs(x.score - x.synapse_score))[:5]:
        print(f"   {x.company} | {x.title} | synapse={x.synapse_score} cortex={x.score}")


def cmd_eval(a, uid):
    """Deterministic vs LLM scorer against real decisions. LLM results are cached per job + provider."""
    from cortex.agents.scorer import LLMScore, LLMScorer
    from cortex.core.ratelimit import NoLimit
    from cortex.eval import EvalAborted, format_report, run_eval
    from cortex.llm.router import build_route

    cfg, audit = load_config(a.config), AuditLog()
    scorer = None
    if a.exclude_fields is not None and a.provider == "none":
        raise SystemExit("--exclude-fields only applies to an LLM run: add --provider")
    # Default comes from config (llm.scorer_exclude_fields); "none" means include every field.
    raw = a.exclude_fields if a.exclude_fields is not None else ",".join(cfg["llm"].get("scorer_exclude_fields", []))
    excl = frozenset(x.strip() for x in raw.split(",") if x.strip() and x.strip() != "none")
    if a.provider != "none":
        only = None if a.provider == "route" else a.provider
        router = build_route("scorer", cfg, audit, schema=LLMScore.model_json_schema(), only=only)
        # The router rate-limits per provider; a second limiter here would only slow every call down.
        scorer = LLMScorer(router, NoLimit(), audit, cfg["scoring"]["bands"], exclude_fields=excl,
                           profile=_profile(cfg, use=False if a.no_profile else None))

    def progress(done, total, live, cached, unscored, secs):
        if done % 10 and done != total:
            return
        eta = f"~{(total - done) * secs / live / 60:.0f} min left if the rest is uncached" if live else "cache only so far"
        print(f"  {done}/{total}  live={live} cached={cached} unscored={unscored}  {secs / 60:.1f} min elapsed, {eta}",
              file=sys.stderr, flush=True)
    try:
        print(format_report(run_eval(_session(), uid, scorer, progress=progress if scorer else None)))
    except EvalAborted as e:
        raise SystemExit(f"eval stopped: {e}") from None


def _profile(cfg: dict, master_path: str = "master_resume.yaml", use: bool | None = None) -> str | None:
    """Skills-only candidate profile for the cloud scorer (config llm.scorer_profile), or None for the generic one."""
    from pathlib import Path

    from cortex.agents.scorer import candidate_profile
    from cortex.core.resume import load_master
    if not (cfg["llm"].get("scorer_profile", False) if use is None else use):
        return None
    if Path(master_path).exists():
        return candidate_profile(load_master(master_path))
    skills = _skills_file()
    if skills is not None and skills.get("profile"):    # cloud run: the exported skills-only profile
        return skills["profile"]
    print(f"note: {master_path} not found; scoring with the generic profile", file=sys.stderr)
    return None


def _skills_file() -> dict | None:
    """skills_profile.json from `cortex export-skills` (the cloud job's stand-in for the master resume)."""
    import json
    from pathlib import Path
    p = Path(os.getenv("CORTEX_SKILLS_FILE", "skills_profile.json"))
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text())
    except ValueError:                     # empty / broken file (e.g. an unset GitHub secret): not a crash
        print(f"note: {p.name} is empty or not JSON; scoring without the skills profile", file=sys.stderr)
        return None
    return d if isinstance(d, dict) else None


def _build_scorer(cfg: dict, audit, provider: str = "route", profile: str | None = None):
    from cortex.agents.scorer import LLMScore, LLMScorer
    from cortex.core.ratelimit import NoLimit
    from cortex.llm.router import build_route
    excl = frozenset(cfg["llm"].get("scorer_exclude_fields", []))
    router = build_route("scorer", cfg, audit, schema=LLMScore.model_json_schema(),
                         only=None if provider == "route" else provider)
    return LLMScorer(router, NoLimit(), audit, cfg["scoring"]["bands"], exclude_fields=excl, profile=profile)


def _compute_fits(ses, uid, master_path: str = "master_resume.yaml") -> int:
    from pathlib import Path

    from cortex.agents.batch_score import compute_fits
    from cortex.core.resume import load_master
    from cortex.core.skillfit import SkillMatcher
    if Path(master_path).exists():
        return compute_fits(ses, uid, SkillMatcher(load_master(master_path)))
    skills = _skills_file()
    return compute_fits(ses, uid, SkillMatcher.from_export(skills["matcher"])) if skills and skills.get("matcher") else 0


def cmd_web(a, uid):
    """The FastAPI dashboard, bound to 127.0.0.1 only. Same Google sign-in as the hosted one: set
    CORTEX_PUBLIC_URL=http://127.0.0.1:<port> and add <that>/auth/callback to the OAuth client."""
    import uvicorn

    from cortex.web.app import create_app
    from cortex.web.settings import SettingsError, load_settings
    try:
        settings = load_settings()
    except SettingsError as e:
        raise SystemExit(str(e)) from None
    uvicorn.run(create_app(settings), host="127.0.0.1", port=a.port, log_level="warning")


def cmd_export_skills(a, uid):
    """Write skills_profile.json: skill terms + the skills-only scorer profile, for the cloud daily job.
    The master resume itself never leaves this machine."""
    import json
    from pathlib import Path

    from cortex.agents.scorer import candidate_profile
    from cortex.core.resume import load_master
    from cortex.core.skillfit import SkillMatcher
    master = load_master(a.master)
    out = {"profile": candidate_profile(master), "matcher": SkillMatcher(master).export()}
    p = Path(a.out)
    p.write_text(json.dumps(out, indent=1))
    p.chmod(0o600)
    print(f"wrote {p}: {len(out['matcher']['have'])} skill terms + the skills-only profile "
          "(no bullets, employers, metrics or contact). Paste its contents into the GitHub secret CORTEX_SKILLS_JSON.")


def cmd_score(a, uid):
    """LLM-score new jobs (to_apply, ungated, not dup, not flagged, not scored yet). Newest first."""
    from cortex.agents.batch_score import score_new
    cfg, audit, ses = load_config(a.config), AuditLog(), _session()
    print(f"skill-fit computed for {_compute_fits(ses, uid)} new/changed jobs (local, no LLM)")
    scorer = _build_scorer(cfg, audit, a.provider, profile=_profile(cfg))
    limit = a.limit or cfg.get("daily", {}).get("score_limit", 100)

    def progress(i, n):
        if i % 10 == 0 or i == n:
            print(f"  {i}/{n}", file=sys.stderr, flush=True)
    r = score_new(ses, uid, scorer, limit=limit, progress=progress)
    print(f"candidates={r.candidates} scored={r.scored} kept_rule_score={r.unscored}"
          + (f"\nstopped early: {r.stopped_early}" if r.stopped_early else ""))


def _digest_fn(cfg, uid, audit, dry_run):
    from datetime import date

    from cortex.core.secrets import get_secret
    from cortex.notify.digest import render, run_digest, subject

    def digest(ses, notes):
        d, status = run_digest(ses, uid, date.today(), cfg=cfg, dry_run=dry_run, notes=notes, audit=audit,  # noqa: DTZ011
                               address=get_secret("GMAIL_ADDRESS", required=False),
                               password=get_secret("GMAIL_APP_PASSWORD", required=False))
        if dry_run:
            if _public_log():
                print(f"digest (dry run): {d.new_total} new jobs; content not printed (public log)")
            else:
                print(f"Subject: {subject(d)}\n\n{render(d)}")
        return status
    return digest


def cmd_digest(a, uid):
    """Build the email digest; send it to your own GMAIL_ADDRESS (or print it with --dry-run)."""
    from cortex.notify.digest import DigestError
    cfg, audit = load_config(a.config), AuditLog()
    try:
        print(_digest_fn(cfg, uid, audit, a.dry_run)(_session(), []))
    except DigestError as e:
        raise SystemExit(f"digest not sent: {e}") from None


def cmd_daily(a, uid):
    """fetch -> LLM-score new jobs -> digest. What launchd runs. One failing step never stops the rest."""
    from datetime import datetime

    from cortex.agents.batch_score import score_new
    from cortex.daily import run_daily
    from cortex.sources.ats import fetch_all, skipped_here
    cfg, audit, ses = load_config(a.config), AuditLog(), _session()
    dcfg = cfg.get("daily", {})
    careers_on = bool(((cfg.get("sources") or {}).get("careers") or {}).get("enabled"))
    has_boards = bool((cfg.get("sources") or {}).get("ats", {}).get("boards")) or careers_on
    dry = a.dry_run   # dry run = read and report only: no writes anywhere, no LLM calls, no email

    def fetch(s):
        found = None
        if careers_on:   # find careers boards for companies the LinkedIn/Naukri feed keeps showing
            from cortex.sources.careers import discover
            found = discover(s, cfg, uid, dry_run=dry)
        res = fetch_all(s, cfg, uid, audit=audit, dry_run=dry, skip_ats=skipped_here(cfg))
        if careers_on and not dry:   # LinkedIn/Naukri job -> the same posting on the company's own site
            from cortex.sources.careers import link_careers
            linked = link_careers(s, cfg, uid)
            if res:
                res[0].careers_note = (f"careers sites: {found['found']} found of {found['probed']} companies "
                                       f"checked, {linked} LinkedIn/Naukri jobs linked to the company site")
        audit.log("careers", "daily", user_id=uid, **(found or {}), dry_run=dry)
        return res
    fetch = fetch if has_boards and not a.no_fetch else None
    sync_step = None
    if (cfg.get("sheets") or {}).get("enabled") and not a.no_sync:
        from cortex.sources.sheets_sync import client_from_config, sync
        sync_step = lambda s: sync(s, cfg, uid, client_from_config(cfg), audit=audit, dry_run=dry)
    inbox_step = None
    if (cfg.get("gmail") or {}).get("enabled") and not a.no_inbox:
        from cortex.sources.gmail_inbox import client_from_config as gmail_client
        from cortex.sources.gmail_inbox import scan
        inbox_step = lambda s: scan(s, cfg, uid, gmail_client(cfg), audit=audit, dry_run=dry)
    has_actors = bool((cfg.get("sources") or {}).get("apify", {}).get("actors"))
    pull = None
    if has_actors and not a.no_pull:
        from cortex.sources.apify import pull_all
        pull = lambda s: pull_all(s, cfg, uid, audit=audit, dry_run=dry)
    score = None
    if not a.no_score:
        def score(s):
            from cortex.agents.batch_score import BatchResult, candidates
            scorer = _build_scorer(cfg, audit, profile=_profile(cfg))
            limit = dcfg.get("score_limit", 100)
            if dry:
                return BatchResult(candidates=len(candidates(s, uid, limit, scorer)), dry_run=True)
            _compute_fits(s, uid)
            return score_new(s, uid, scorer, limit=limit)
    from cortex.daily import already_done, local_today, record_run
    day = local_today(cfg)
    if a.once_per_day and not dry:
        dcfg = cfg.get("daily") or {}
        why = already_done(ses, uid, day, counts_from=dcfg.get("guard_counts_from"),
                           timezone=dcfg.get("timezone", "Asia/Kolkata"))
        if why:
            print(f"cortex daily: skipped ({why})")
            return
    print(f"[{datetime.now():%Y-%m-%d %H:%M}] cortex daily")  # noqa: DTZ005 (local time for the log)
    res = run_daily(ses, cfg, uid, datetime.now().date(), fetch=fetch, score=score, pull=pull, sync=sync_step,  # noqa: DTZ005
                    inbox=inbox_step,
                    digest=_digest_fn(cfg, uid, audit, a.dry_run), audit=audit)
    if inbox_step is not None and not dry:     # anything the inbox step found waiting on a reply: alert now
        from cortex.notify.digest import DigestError
        from cortex.notify.reply_alert import send_new_alerts
        try:
            in_digest = str(res.digest_status).startswith("sent")
            sent = send_new_alerts(ses, uid, address=get_secret("GMAIL_ADDRESS", required=False),
                                   password=get_secret("GMAIL_APP_PASSWORD", required=False),
                                   covered_by_digest=in_digest)
            if sent:
                res.notes.append(f"reply alert: {sent} {'listed in the digest' if in_digest else 'emailed'}")
        except DigestError as e:
            res.notes.append(f"reply alert FAILED: {str(e).split(':')[0]}")
    from cortex.daily import public_notes
    for n in (public_notes(res.notes) if _public_log() else res.notes):
        print(f"  {n}")
    print(f"  digest: {res.digest_status}")
    if not dry:
        record_run(ses, uid, day, res.failed_steps)
    if res.failed_steps:
        raise SystemExit(f"failed steps: {', '.join(res.failed_steps)}")


def cmd_schedule(a, uid):
    """Print or install a launchd job (macOS): `daily` (cortex daily) or `workday` (cortex fetch --ats workday)."""
    from pathlib import Path

    from cortex.schedule import JOBS, find_cortex_bin, install, job_time, render_plist
    hour, minute = job_time(load_config(a.config), a.job)
    label, _, logname = JOBS[a.job]
    repo, exe = Path.cwd().resolve(), find_cortex_bin()
    if not a.install:
        sys.stdout.write(render_plist(repo, exe, hour, minute, a.job).decode())
        print(f"\n(preview: run `cortex schedule --job {a.job} --install` from the repo folder to install for "
              f"{hour:02d}:{minute:02d})")
        return
    path = install(repo, exe, hour, minute, job=a.job)
    print(f"wrote {path}\nnow load it (once):\n  launchctl unload {path} 2>/dev/null; launchctl load {path}\n"
          f"check: launchctl list | grep {label}    log: {repo / 'data' / logname}\n"
          f"stop:  launchctl unload {path}")


def cmd_tailor(a, uid):
    """Start one tailoring run. It pauses at the approval gate; approve or reject in the dashboard."""
    from cortex.agents.tailor import Tailor
    from cortex.agents.track_tailor import TrackError, TrackTailor
    from cortex.agents.truth_guard import TruthGuard
    from cortex.core.ratelimit import NoLimit
    from cortex.core.resume import TailoredResume, load_master
    from cortex.graph import Deps, build_graph, start_tailoring
    from cortex.llm.router import build_route

    cfg, master, audit, ses = load_config(a.config), load_master(a.master), AuditLog(), _session()
    tcfg = cfg.get("tailor", {})
    job = ses.get(JobRow, a.job_id)
    if job is not None and job.user_id == uid and not a.force:
        from cortex.sources.linkedin_status import check_before_tailor
        verdict = check_before_tailor(ses, cfg, uid, job)
        if verdict == "closed":
            raise SystemExit(f"job {a.job_id}: LinkedIn says it's no longer accepting applications; marked "
                             "not_accepting, nothing tailored. (--force to tailor anyway)")
        if verdict == "unknown":
            print(f"job {a.job_id}: couldn't confirm it's still open (LinkedIn unclear or throttled); tailoring anyway")
    mode = a.mode or tcfg.get("mode", "track")
    router = None
    if mode in ("track", "original"):
        try:
            tailor = TrackTailor(master, tcfg.get("track_map"), tcfg.get("default_track", "data_engineer"),
                                 override=a.track, original=mode == "original")
        except TrackError as e:
            raise SystemExit(f"track mode: {e}. Add tracks, or run with --mode llm") from None
    else:
        router = build_route("tailor", cfg, audit, schema=TailoredResume.model_json_schema(), only=a.provider)
        tailor = Tailor(router, master, NoLimit(), audit,   # the router rate-limits per provider
                        cover_note=tcfg.get("cover_note", False))
    app = build_graph(Deps(session_factory=lambda: ses, audit=audit, guard=TruthGuard(master), tailor=tailor),
                      _checkpointer())
    st = start_tailoring(app, ses, uid, a.job_id)
    used = (st.get("resume") or {}).get("based_on") or (router.served_by if router else None) or "-"
    print(f"job {a.job_id}: {st['status']} (attempts={st.get('attempts', 0)}, based on {used})")
    for v in st.get("violations") or []:
        print(f"   {v}")
    if st["status"] == "pending_approval":
        print("   open the dashboard to approve or reject")


def packet_builder(master_path: str = "master_resume.yaml", contact_path: str = "contact.yaml",
                   answers_path: str = "answers.yaml", originals_dir: str | None = None):
    """PacketBuilder from the local master + contact (+ optional answers) files, or (None, reason)."""
    from cortex.agents.packet import PacketBuilder, PacketError, load_contact
    from cortex.agents.workday import load_answers
    from cortex.core.resume import load_master
    try:
        tcfg = load_config().get("tailor", {})
        odir = originals_dir or tcfg.get("originals_dir", "resumes")
        return PacketBuilder(load_master(master_path), load_contact(contact_path), answers=load_answers(answers_path),
                             originals_dir=odir, originals=tcfg.get("originals") or {}), None
    except (OSError, ValueError, PacketError) as e:
        return None, str(e)


def cmd_packet(a, uid):
    """Build (or retry) the packet for an approved job: resume.pdf + job.md under packets/."""
    from cortex.graph import Deps, build_graph, build_packet

    builder, why = packet_builder(a.master, a.contact)
    if builder is None:
        raise SystemExit(f"cannot build packets: {why}")
    ses = _session()
    app = build_graph(Deps(session_factory=lambda: ses, audit=AuditLog(), packet=builder), _checkpointer())
    st = build_packet(app, ses, uid, a.job_id)
    print(f"job {a.job_id}: packet at {st['packet_path']}  (CORTEX never submits: apply yourself)")


def _choice_context(contact, answers, company: str, master):
    import re as _re

    from cortex.agents.workday_choices import ChoiceContext
    loc = contact.location or ""
    country = getattr(contact, "country", None) or (loc.rsplit(",", 1)[-1].strip() if "," in loc else "")
    m = _re.match(r"\s*\+(\d{1,3})", contact.phone or "")
    return ChoiceContext(answers, country, m.group(1) if m else "", company or "",
                         tuple(r.employer for r in master.roles))


def cmd_workday_fill(a, uid):
    """Type your details into a Workday application you have open. Never clicks anything, never submits."""
    import json

    from cortex.agents.packet import load_contact, packet_resume
    from cortex.agents.workday import load_answers
    from cortex.agents.workday_browser import open_browser
    from cortex.agents.workday_fill import (
        build_plan,
        inspect,
        is_workday,
        load_fmap,
        run,
    )
    from cortex.core.resume import TailoredResume, load_master
    from cortex.db.schema import PacketRow, TailoredResumeRow

    ses = _session()
    job = ses.get(JobRow, a.job_id)
    if job is None or job.user_id != uid:
        raise SystemExit("job not found")
    start = a.url or (job.url if is_workday(job.url or "") else None)
    if a.url and not is_workday(a.url):
        raise SystemExit("--url must be an https Workday link (*.myworkdayjobs.com / *.myworkday.com / *.workday.com)")
    plan = None
    if not a.inspect:
        tr = ses.scalars(select(TailoredResumeRow).where(
            TailoredResumeRow.user_id == uid, TailoredResumeRow.job_id == a.job_id,
            TailoredResumeRow.status == "approved").order_by(TailoredResumeRow.id.desc())).first()
        if tr is None:
            raise SystemExit("no approved resume for this job: run `cortex tailor` and approve it in the dashboard first")
        pk = ses.scalars(select(PacketRow.path).where(PacketRow.user_id == uid, PacketRow.job_id == a.job_id)
                         .order_by(PacketRow.id.desc())).first()
        plan = build_plan(load_master(a.master), TailoredResume.model_validate(json.loads(tr.resume_json)),
                          load_contact(a.contact), load_answers(), packet_resume(pk) if pk else None)
    pw, browser, page = open_browser(start)
    try:
        if a.inspect:
            input("Open the Workday page you want to map, then press Enter here... ")
            print("\n".join(inspect(page)))
            return
        print("Log in and open the application in the browser window."
              + ("" if start else " (Paste the Workday apply link into its address bar.)"))
        choices = None
        if not a.type_only:
            choices = _choice_context(load_contact(a.contact), load_answers(), job.company, load_master(a.master))
            print("CORTEX fills EMPTY fields, picks dropdown/radio answers from your contact.yaml / answers.yaml and "
                  "presses Save and Continue on finished pages. It stops on Review: Submit is yours. It never ticks "
                  "checkboxes. Close the browser window when you're done.")
        else:
            print("CORTEX only types into EMPTY fields. It never clicks anything. Close the browser window when done.")

        def left(step, labels):
            print(f"  YOUR TURN on '{step or 'this page'}': " + "; ".join(labels[:8]))
        st = run(page, plan, load_fmap(a.fields), on_fill=lambda k: print(f"  filled {'/'.join(map(str, k))}"),
                 choices=choices, on_left=left)
        AuditLog().log("workday_fill", "session", user_id=uid, job_id=a.job_id, filled=st.filled, chosen=st.chosen,
                       advanced=st.advanced)
        print(f"done: {st.filled} typed, {st.chosen} picked, {st.advanced} pages continued. "
              "Submit was (and always is) yours.")
    finally:
        try:
            browser.close()
        finally:
            pw.stop()


def cmd_track(a, uid):
    """Record what happened: applied / shortlisted / interview / offer / rejected. Forward-only, audit-logged."""
    from datetime import date

    from cortex.agents.tracker import TrackerError, update_status
    ses = _session()   # keep a reference: the job is printed after the update
    try:
        job = update_status(ses, uid, a.job_id, a.status, note=a.note,
                            on=date.fromisoformat(a.date) if a.date else None, audit=AuditLog())
    except (TrackerError, ValueError) as e:
        raise SystemExit(f"not recorded: {e}") from None
    if getattr(a, "via", None):
        from cortex.sources.careers import set_applied_via
        set_applied_via(ses, uid, job, a.via)
    print(f"job {a.job_id}: {job.company} | {job.title} -> {job.status}"
          + (f" on {job.applied_date}" if a.status == "applied" else "")
          + (f" (via {a.via})" if getattr(a, "via", None) else ""))


def cmd_careers(a, uid):
    """Probe frequent LinkedIn/Naukri companies for a public careers board; link jobs to the same posting there."""
    from cortex.sources.careers import discover, link_careers
    cfg, ses = load_config(a.config), _session()
    r = discover(ses, cfg, uid, dry_run=a.dry_run)
    print(f"careers sites: probed {r['probed']} companies, found {r['found']}"
          + (" (dry run: nothing saved)" if a.dry_run else ""))
    if not a.dry_run:
        print(f"linked {link_careers(ses, cfg, uid)} LinkedIn/Naukri jobs to the company's own posting "
              "(boards are read by `cortex fetch` / the daily run)")


def cmd_report(a, uid):
    """Applications by status, response rate, applications per week, follow-ups due."""
    from datetime import date

    from cortex.agents.tracker import followups, format_report, report
    ses, today = _session(), date.today()  # noqa: DTZ011 (the user's local date is what's meant)
    tcfg = load_config(a.config).get("tracker", {})
    fups = followups(ses, uid, today, tcfg.get("followup_days", 7), tcfg.get("stale_days", 30))
    print(format_report(report(ses, uid, today), fups))
    from cortex.sources.careers import response_by_channel
    print("response by channel (shortlisted / interview / offer):")
    for via, n, r in response_by_channel(ses, uid):
        print(f"  {via:<11} {r}/{n}" + (f"  {r / n:.0%}" if n else ""))


def cmd_undo(a, uid):
    """Revert the last status change CORTEX recorded for a job (history keeps an 'undo' event)."""
    from cortex.agents.tracker import TrackerError, undo
    ses = _session()
    try:
        job = undo(ses, uid, a.job_id, note=a.note, audit=AuditLog())
    except TrackerError as e:
        raise SystemExit(f"not undone: {e}") from None
    print(f"job {a.job_id}: {job.company} | {job.title} -> back to {job.status}")


def cmd_close_stale(a, uid):
    """Mark applications with no reply for N days as no_response. Dry run unless --yes."""
    from datetime import date

    from cortex.agents.tracker import close_stale
    days = a.days or load_config(a.config).get("tracker", {}).get("stale_days", 30)
    rows = close_stale(_session(), uid, date.today(), days, dry_run=not a.yes, audit=AuditLog())  # noqa: DTZ011
    for r in rows:
        print(f"  {r['days_quiet']:>3}d quiet  [{r['job_id']}] {r['company']} | {r['role']}")
    print(f"{len(rows)} applications quiet for {days}+ days: "
          + ("marked no_response" if a.yes else "dry run, nothing changed (add --yes to mark them no_response)"))


def cmd_llm_check(a, uid):
    """Ping every configured provider with a tiny JSON prompt. Prints OK/latency or the (redacted) error."""
    import time

    from cortex.llm.providers import ProviderError, build_provider

    prompt = 'Reply with only this JSON object: {"ok": true}'
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
    for name, spec in load_config(a.config)["llm"]["providers"].items():
        try:
            p = build_provider(name, spec)
        except RuntimeError as e:          # missing key
            print(f"{name:<16} MISSING  {e}")
            continue
        t0 = time.monotonic()
        try:
            out = p.complete(prompt, schema=schema)
        except ProviderError as e:
            print(f"{name:<16} ERROR    {e}")
            continue
        print(f"{name:<16} OK       {time.monotonic() - t0:5.1f}s  model={p.model}  reply={out.strip()[:40]!r}")


def cmd_bench(a, uid):
    """Benchmark local models on the real tailor task (your master resume x N real jobs)."""
    from cortex.bench import format_bench, run_bench
    from cortex.core.resume import load_master
    from cortex.llm.providers import build_provider

    cfg = load_config(a.config)
    specs = cfg["llm"]["providers"]
    names = a.providers.split(",")
    unknown = [n for n in names if n not in specs]
    if unknown:
        raise SystemExit(f"unknown provider(s) {unknown}; configured: {sorted(specs)}")
    providers = [build_provider(n, specs[n]) for n in names]
    runs = run_bench(_session(), uid, load_master(a.master), providers, AuditLog(), n_jobs=a.jobs)
    print(format_bench(runs))


def _public_log() -> bool:
    """CORTEX_PUBLIC_LOG=1 (the GitHub Actions workflow; the repo is PUBLIC, so anyone can read its logs):
    print counts only. No companies, titles, email subjects, URLs or tracebacks."""
    return os.getenv("CORTEX_PUBLIC_LOG") == "1"


def main(argv=None):
    if _public_log():
        try:
            return _main(argv)
        except SystemExit as e:
            if isinstance(e.code, str):     # messages are written for a private terminal: keep only the gist
                print(e.code.split(":", 1)[0][:80], file=sys.stderr)
                raise SystemExit(1) from None
            raise
        except Exception as e:  # noqa: BLE001 — a traceback could carry job data or SQL parameters
            print(f"cortex failed: {type(e).__name__}", file=sys.stderr)
            raise SystemExit(1) from None
    return _main(argv)


def _main(argv=None):
    p = argparse.ArgumentParser(prog="cortex")
    p.add_argument("--config", default=None)
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("import", help="import SYNAPSE tracker CSV exports (master first, then batches)")
    i.add_argument("files", nargs="+")
    i.set_defaults(fn=cmd_import)
    co = sub.add_parser("check-open", help="are recent LinkedIn to_apply jobs still open? (opt-in, slow on purpose)")
    co.add_argument("--dry-run", action="store_true", help="check and report; change nothing")
    co.add_argument("--limit", type=int, default=None, help="max jobs this run (capped by config max_per_run)")
    co.set_defaults(fn=cmd_check_open)
    wf = sub.add_parser("workday-fill", help="fill an open Workday application up to Review (never submits)")
    wf.add_argument("job_id", type=int)
    wf.add_argument("--url", default=None, help="the Workday apply link (https://<company>.wd*.myworkdayjobs.com/...)")
    wf.add_argument("--inspect", action="store_true", help="print the page's field ids (no values) to fix the map")
    wf.add_argument("--fields", default="workday_fields.yaml")
    wf.add_argument("--master", default="master_resume.yaml")
    wf.add_argument("--contact", default="contact.yaml")
    wf.add_argument("--type-only", action="store_true", help="old behaviour: type into text fields, click nothing")
    wf.set_defaults(fn=cmd_workday_fill)
    sy = sub.add_parser("sync", help="two-way sync with your Google Sheet tracker (Status column only)")
    sy.add_argument("--dry-run", action="store_true", help="show what would change; write nothing anywhere")
    sy.set_defaults(fn=cmd_sync)
    ga = sub.add_parser("gmail-auth", help="one-time sign-in: let CORTEX read (only) your Gmail")
    ga.set_defaults(fn=cmd_gmail_auth)
    rc = sub.add_parser("reply-check", help="Gmail scan + an alert email for anything waiting on your reply")
    rc.add_argument("--dry-run", action="store_true", help="show what would be alerted; record and send nothing")
    rc.set_defaults(fn=cmd_reply_check)
    ib = sub.add_parser("inbox", help="find rejection / interview emails for your applications and record them")
    ib.add_argument("--dry-run", action="store_true", help="show what it would record; record nothing")
    ib.add_argument("--days", type=int, help="look back N days (default gmail.lookback_days)")
    ib.set_defaults(fn=cmd_inbox)
    pl = sub.add_parser("pull", help="read SYNAPSE's recent Apify datasets (APIFY_TOKEN in .env); never starts runs")
    pl.add_argument("--dry-run", action="store_true", help="show what would be added; save nothing")
    pl.set_defaults(fn=cmd_pull)
    f = sub.add_parser("fetch", help="pull postings from public ATS boards (Greenhouse/Lever/Ashby) in config.yaml")
    f.add_argument("--board", default=None, help="only this board, e.g. greenhouse:databricks")
    f.add_argument("--dry-run", action="store_true", help="fetch and show what would be added; save nothing")
    f.add_argument("--ats", default=None, choices=["greenhouse", "lever", "ashby", "workday"],
                   help="only boards of this kind (the Mac runs `--ats workday`: Workday blocks cloud runners)")
    f.set_defaults(fn=cmd_fetch)
    sc = sub.add_parser("score", help="LLM-score new jobs and keep the results (digest + dashboard rank by them)")
    sc.add_argument("--limit", type=int, default=None, help="max jobs this run (default: config daily.score_limit)")
    sc.add_argument("--provider", default="route", help="route (default: fallback chain) or one provider name")
    sc.set_defaults(fn=cmd_score)
    dg = sub.add_parser("digest", help="email yourself today's digest (GMAIL_ADDRESS + GMAIL_APP_PASSWORD in .env)")
    dg.add_argument("--dry-run", action="store_true", help="print it instead of sending")
    dg.set_defaults(fn=cmd_digest)
    dl = sub.add_parser("daily", help="pull -> fetch -> score -> digest (what the schedule runs)")
    dl.add_argument("--dry-run", action="store_true",
                    help="read and report only: nothing written (sheet, database), no LLM calls, digest printed not sent")
    dl.add_argument("--once-per-day", action="store_true",
                    help="skip if today's run already finished (the extra schedule slots use this)")
    dl.add_argument("--no-fetch", action="store_true")
    dl.add_argument("--no-pull", action="store_true")
    dl.add_argument("--no-sync", action="store_true")
    dl.add_argument("--no-inbox", action="store_true")
    dl.add_argument("--no-score", action="store_true")
    dl.set_defaults(fn=cmd_daily)
    sh = sub.add_parser("schedule", help="show / install the macOS launchd job for `cortex daily`")
    sh.add_argument("--install", action="store_true", help="write the plist into ~/Library/LaunchAgents")
    sh.add_argument("--job", default="daily", choices=["daily", "workday"],
                    help="daily = cortex daily; workday = fetch Workday careers sites from this Mac")
    sh.set_defaults(fn=cmd_schedule)
    sub.add_parser("stats").set_defaults(fn=cmd_stats)
    sub.add_parser("compare").set_defaults(fn=cmd_compare)
    e = sub.add_parser("eval", help="deterministic vs LLM scorer against applied/interview/offer labels")
    e.add_argument("--provider", default="none",
                   help="none | route (the configured scorer fallback chain) | one provider name from config.yaml")
    e.add_argument("--exclude-fields", default=None,
                   help="job fields left out of the LLM prompt (default: llm.scorer_exclude_fields in config, "
                        "currently stack_fit); 'none' = include every field")
    e.add_argument("--no-profile", action="store_true",
                   help="score with the generic candidate line instead of your skills profile (ablation)")
    e.set_defaults(fn=cmd_eval)
    t = sub.add_parser("tailor", help="tailor a resume for one job; pauses for approval in the dashboard")
    t.add_argument("job_id", type=int)
    t.add_argument("--force", action="store_true", help="skip the is-it-still-open check")
    t.add_argument("--mode", choices=["original", "track", "llm"], default=None,
                   help="track (default): pick one of your curated resumes and reorder bullets; llm: rewrite with Ollama")
    t.add_argument("--track", default=None, help="force a track, e.g. oracle_dba (default: from the job's track)")
    t.add_argument("--provider", default=None, help="llm mode: pin one provider (must be local)")
    t.add_argument("--master", default="master_resume.yaml")
    t.set_defaults(fn=cmd_tailor)
    k = sub.add_parser("packet", help="build/retry the PDF packet for an approved job")
    k.add_argument("job_id", type=int)
    k.add_argument("--master", default="master_resume.yaml")
    k.add_argument("--contact", default="contact.yaml")
    k.set_defaults(fn=cmd_packet)
    for status in ("applied", "shortlisted", "interview", "offer", "rejected", "no_response", "not_accepting"):
        name = "expired" if status == "not_accepting" else status.replace("_", "-")
        s = sub.add_parser(name, help="record: the posting no longer accepts applications" if name == "expired"
                           else f"record: job is now {status}")
        s.add_argument("job_id", type=int)
        s.add_argument("--note", default=None)
        if status == "applied":
            s.add_argument("--date", default=None, help="YYYY-MM-DD (default: today)")
            s.add_argument("--via", choices=("careers", "easy_apply", "referral", "recruiter", "other"),
                           default=None, help="how you applied (feeds the response-by-channel report)")
        s.set_defaults(fn=cmd_track, status=status, date=None, via=None)
    cr = sub.add_parser("careers", help="find company careers sites + link LinkedIn/Naukri jobs to them")
    cr.add_argument("--dry-run", action="store_true")
    cr.set_defaults(fn=cmd_careers)
    sub.add_parser("report", help="applications, response rate, follow-ups due").set_defaults(fn=cmd_report)
    u = sub.add_parser("undo", help="revert the last status change recorded for a job (e.g. 'applied' by mistake)")
    u.add_argument("job_id", type=int)
    u.add_argument("--note", default=None)
    u.set_defaults(fn=cmd_undo)
    c = sub.add_parser("close-stale", help="mark applications with no reply for N days as no_response (dry run)")
    c.add_argument("--days", type=int, default=None, help="default: config tracker.stale_days (30)")
    c.add_argument("--yes", action="store_true", help="actually change them (default: preview only)")
    c.set_defaults(fn=cmd_close_stale)
    sub.add_parser("llm-check", help="ping every configured LLM provider").set_defaults(fn=cmd_llm_check)
    w = sub.add_parser("web", help="run the dashboard on this computer (http://127.0.0.1:8000)")
    w.add_argument("--port", type=int, default=8000)
    w.set_defaults(fn=cmd_web)
    ex = sub.add_parser("export-skills", help="write skills_profile.json (skills only) for the cloud daily job")
    ex.add_argument("--master", default="master_resume.yaml")
    ex.add_argument("--out", default="skills_profile.json")
    ex.set_defaults(fn=cmd_export_skills)
    mg = sub.add_parser("migrate-db", help="one-time copy of the local SQLite data into Neon (dry run unless --yes)")
    mg.add_argument("--from", dest="source", default="sqlite:///data/cortex.db")
    mg.add_argument("--to", default=None, help="default: CORTEX_DB_URL from .env")
    mg.add_argument("--audit", default="data/audit.log", help="audit file to copy into the chain")
    mg.add_argument("--yes", action="store_true", help="actually copy")
    mg.set_defaults(fn=cmd_migrate_db)
    b = sub.add_parser("bench", help="benchmark local models on the real tailor task")
    b.add_argument("--providers", default="ollama_8b,ollama_granite", help="comma-separated provider names")
    b.add_argument("--jobs", type=int, default=5)
    b.add_argument("--master", default="master_resume.yaml")
    b.set_defaults(fn=cmd_bench)
    a = p.parse_args(argv)
    a.fn(a, os.getenv("CORTEX_USER_ID", "surya"))


if __name__ == "__main__":
    sys.exit(main())
