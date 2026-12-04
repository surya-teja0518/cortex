# CORTEX

A multi-agent job-search system I built for, and use on, my own job search. It finds and ranks jobs, watches my
inbox for replies I must not miss, and prepares applications. It never applies for me: it prepares, **I** submit.

## What it does every day (live since 2026-11-19)

```
Apify scrapes (Mon/Wed/Fri 10:00 + 10:20 IST)  ──►  cron-job.org, 10:45 IST  ──►  GitHub Actions: cortex daily
   LinkedIn + Naukri, 10 saved searches              exact trigger                pull → sanitize → dedupe → gates
                                                                                   → skill fit → LLM score → digest
                                                                                          │
                       Neon Postgres (shared state) ◄─────────────────────────────────────┘
                                │
   Gmail (read-only), every 2 h ─┤  reply alerts: emails waiting on MY answer → alert email + dashboard
                                │
          Phone / any device ───┘  FastAPI + HTMX dashboard on Vercel (Google sign-in, one allowed account)
```

- **Device-agnostic:** I use a Mac, a Windows PC and a phone and can't know which is on at 10:45, so nothing
  scheduled runs on my machines. Shared state is one Neon Postgres database; LangGraph checkpoints live there
  too, so an approval made on the phone resumes the same graph thread a computer started.
- **Daily digest email** (to my own address only): per job the score and band, location, posting age, years
  asked, which of my three resumes fits, skill fit, and the scorer's reasons and red flags, plus application
  updates and follow-ups due. Its only links go to my own dashboard; posting URLs never appear in it.
- **Reply alerts:** a read-only Gmail scan flags emails that wait on my answer (CTC / notice period,
  availability, assessment links, recruiter outreach) and alerts me at once. Added after I lost two interview
  processes to unanswered emails. An alert closes itself when my Sent mail shows a reply.
- **Find on LinkedIn, apply on the company's site:** LinkedIn/Naukri find the jobs (hundreds of companies a
  week); CORTEX links each one to the same posting on the company's own careers site when it can, ranks Easy
  Apply lower, and reports the response rate per channel from my own applications.
- **Tracker:** applied → shortlisted → interview → offer / rejected / no response, append-only history with
  undo; clear rejection / interview emails are recorded automatically, ambiguous ones become "check yourself".

## Pipeline (per job)
![CORTEX architecture v2](docs/architecture-v2.png)

`Sources → Sanitizer → Dedupe → Gates → Scorer → Tailor → Truth Guard → [HUMAN APPROVAL] → Packet → Tracker`

A sequential LangGraph state machine. The approval gate is a LangGraph `interrupt`: nothing downstream runs
until I approve in the dashboard. Rate limiter, hash-chained audit log and secrets handling wrap every external call.

## Results (first evaluation, 2026-11-02/03)
An LLM job-relevance scorer (Groq, `openai/gpt-oss-120b`) ranks jobs I actually applied to at the **62nd
percentile**, against a rule-based baseline at chance (51st), on **362 real postings** (60 applied), with ~1.9×
lift in its top bands. An ablation shows it doesn't depend on the upstream pipeline's own fit label.

| | Rules | LLM (default: without `stack_fit`) |
|---|---|---|
| Mean percentile rank of applied jobs (50 = random) | 50.8 | **62.4** (60.8 with `stack_fit`) |
| Applied jobs captured in the top bands (P0/P1) | 0% | **45%**, from 24% of the queue (≈1.89× lift) |
| Pos-vs-neg AUC (15 negatives only) | 0.34 | 0.67 |

Paired over the same 60 applied jobs the LLM beats the rules by +11.5 percentile points (bootstrap one-sided
p = 0.031; 95% CI −0.4 to +23.7, wide at this sample size). Method, confidence intervals, threats to validity:
**[docs/EVALUATION.md](docs/EVALUATION.md)**. A re-run on the current data (1,776 postings, 122 positives,
33 negatives) is in progress; these numbers will be replaced, whichever way they move.

## Security principles
- **Job text is untrusted:** sanitized, injection-flagged, and wrapped in delimiters before any LLM sees it;
  flagged jobs never reach the LLM. Every LLM output is validated with Pydantic, with retry and a deterministic fallback.
- **Truth Guard** blocks resume claims that aren't in the master resume. The resume never goes to a cloud LLM;
  the scorer gets a skills-only profile (no employers, clients, metrics or contact details, test-enforced).
- **No auto-apply, no LinkedIn automation, no scraping behind logins.**
- **Gmail** uses the `gmail.readonly` scope with local regex rules, no LLM. Email bodies and sender addresses are
  never stored (reply alerts keep the subject and the sender's domain only).
- **Public repo, private data:**
  - Actions logs print counts only and upload no artifacts.
  - Workflows never run for forks.
  - The trigger token can only start workflow runs.
  - The resume, PDFs and contact files are never hosted.
- **Dashboard:**
  - Google OIDC + PKCE, one allowed account.
  - Signed HttpOnly/Secure session cookies.
  - CSRF and Origin checks on every action.
  - CSP without inline scripts; vendored, SRI-pinned HTMX.
- **Audit:** secrets come from env only, and the audit log is tamper-evident (hash chain). `user_id` is on every table.

## Engineering notes (things that broke in production and what fixed them)
- **LangGraph's Postgres `setup()` hung forever:** it uses `CREATE INDEX CONCURRENTLY`, which waits for every
  open transaction. Same migrations, run without `CONCURRENTLY`.
- **The first pull into Neon timed out after 15 min:** one SELECT + INSERT per posting, India → Ohio. Loading
  the job index once and flushing inserts together cut it to ~95 s.
- **GitHub's cron started runs 8–11 h late.** An external trigger (cron-job.org → `workflow_dispatch`) fixed
  it, with a once-per-day guard that ignores runs finishing before the scrapes.
- **Reply alerts alerted on their own emails:** an alert lists the cue words, and the next scan read it back.
  Fixed by ignoring Gmail's `SENT` label and CORTEX's own subjects.

## Tests
559 tests (pytest). CI runs them on every PR on Linux with SQLite, Linux with a real Postgres 17, and Windows.
LLM and HTTP calls are mocked in CI; live providers are exercised from the developer's machine.

## Run it yourself
```
pip install -e ".[dev,web,gmail]" && pytest
cp .env.example .env                       # API keys, Gmail app password, CORTEX_DB_URL (SQLite or Postgres)
cp config.local.example.yaml config.local.yaml
cp contact.example.yaml contact.yaml       # resume header (gitignored)
cp answers.example.yaml answers.yaml       # standard form answers (gitignored)

cortex pull --dry-run      # read recent Apify datasets (read-only; never starts a run)
cortex score               # LLM-score new jobs (cached)
cortex daily --dry-run     # the whole daily run, read-and-report only
cortex reply-check --dry-run   # Gmail: emails waiting on your reply
cortex web                 # the dashboard on 127.0.0.1
cortex tailor <job_id>     # pick the right resume → approval gate → packet
cortex applied|interview|rejected|undo <job_id>
cortex report              # applications, response rate, follow-ups due
cortex eval --provider groq    # rules vs LLM on your own apply/skip history
```
The full command list is in `cortex --help`. Hosting: `api/index.py` + `vercel.json` (dashboard),
`.github/workflows/` (daily run, reply check, tests); Windows setup in [docs/WINDOWS.md](docs/WINDOWS.md).

## Limits (honest)
- **Truth Guard checks claims, not meaning:** it doesn't verify paraphrased prose semantically, and it checks a
  number exists in the same employer's scope, not that it belongs to that exact claim.
- **Workday helper untested:** the autofill (`cortex workday-fill`) uses Workday's common field ids and hasn't
  been run on a live Workday tenant.
- **Company careers sites:** Workday sites (checked live on NVIDIA, Salesforce, Intel, Target, Morgan Stanley,
  Adobe) are read through their public job-search JSON. Workday throttles quickly, so fetching is deliberately
  slow, and it refuses cloud servers (HTTP 429 on every site from GitHub Actions), so Workday is fetched from my
  Mac (a launchd job before the cloud run) and is skipped on days the Mac is off.
- **Careers-site discovery finds few boards:** most large India employers use Workday (site names can't be
  guessed safely, so they're added by hand) or their own portals with no public feed.
- **Rough negatives:** most come from jobs I turned down for experience, so AUC numbers are rough (see EVALUATION.md).

## For AI coding agents
Project context lives in `AGENTS.md` (single source of truth). `CLAUDE.md`, `GEMINI.md` and `.cursor/rules` point to it.
