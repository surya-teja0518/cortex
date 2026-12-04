"""launchd job for `cortex daily` on Surya's Mac (macOS's cron; runs a missed time when the Mac wakes).

Why local and not GitHub Actions: the DB, the master resume and Ollama live on the Mac; shipping them to
CI would put personal data in a cloud runner. The plist holds paths only, never secrets: `cortex` reads
.env from the working directory at run time. Output goes to data/daily.log (gitignored data/).
"""
import plistlib
import shutil
import sys
from pathlib import Path

LABEL = "com.cortex.daily"
# job name -> (launchd label, cortex arguments, log file in data/). "workday" (2026-12-04): Workday blocks
# GitHub's cloud runners (HTTP 429 on every site), so the Mac fetches the Workday careers sites into the shared
# database before the cloud daily run (10:45 IST), which then scores, links and mails them the same morning.
JOBS = {"daily": (LABEL, ["daily"], "daily.log"),
        "workday": ("com.cortex.workday", ["fetch", "--ats", "workday"], "workday.log")}


def job_time(cfg: dict, job: str) -> tuple[int, int]:
    """daily: config daily.hour/minute. workday: config sources.ats.workday.local_time "HH:MM" (default 10:10)."""
    if job == "daily":
        d = cfg.get("daily") or {}
        return int(d.get("hour", 9)), int(d.get("minute", 7))
    t = str((((cfg.get("sources") or {}).get("ats") or {}).get("workday") or {}).get("local_time", "10:10"))
    hh, _, mm = t.partition(":")
    if not (hh.isdigit() and mm.isdigit()):
        raise ValueError(f"sources.ats.workday.local_time must be HH:MM, got {t!r}")
    return int(hh), int(mm)


def plist_dict(repo: Path, cortex_bin: Path, hour: int, minute: int, job: str = "daily") -> dict:
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError("schedule time must be 00:00-23:59")
    label, args, logname = JOBS[job]
    log = str(repo / "data" / logname)
    return {"Label": label, "ProgramArguments": [str(cortex_bin), *args], "WorkingDirectory": str(repo),
            "StartCalendarInterval": {"Hour": hour, "Minute": minute}, "StandardOutPath": log,
            "StandardErrorPath": log, "RunAtLoad": False, "ProcessType": "Background"}


def render_plist(repo: Path, cortex_bin: Path, hour: int, minute: int, job: str = "daily") -> bytes:
    return plistlib.dumps(plist_dict(repo, cortex_bin, hour, minute, job))


def find_cortex_bin() -> Path:
    """The `cortex` next to the running interpreter (the venv's), else whatever is on PATH."""
    here = Path(sys.executable).parent / "cortex"
    if here.exists():
        return here.resolve()
    found = shutil.which("cortex")
    if not found:
        raise FileNotFoundError("can't find the cortex executable: activate the venv and run again")
    return Path(found).resolve()


def install(repo: Path, cortex_bin: Path, hour: int, minute: int, agents_dir: Path | None = None,
            job: str = "daily") -> Path:
    agents_dir = agents_dir or Path.home() / "Library" / "LaunchAgents"
    agents_dir.mkdir(parents=True, exist_ok=True)
    (repo / "data").mkdir(exist_ok=True)
    path = agents_dir / f"{JOBS[job][0]}.plist"
    path.write_bytes(render_plist(repo, cortex_bin, hour, minute, job))
    return path
