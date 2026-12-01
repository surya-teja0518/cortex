"""Richer digest (2026-12-02, Surya: 'give much more detail and context'). Option A: the only links are his own
dashboard (config) + ?job=<integer id>; never a posting URL or anything built from job text."""
import json
import re
from datetime import date

import pytest

from cortex.db.schema import (
    DigestRunRow,
    JobRow,
    LLMScoreCacheRow,
    SkillFitRow,
    get_session,
)
from cortex.notify.digest import build_digest, dashboard_url, render

DASH = "https://cortex-surya.vercel.app"


@pytest.fixture
def ses(tmp_path):
    return get_session(f"sqlite:///{tmp_path}/d.db")


def add_job(ses, **kw):
    j = JobRow(user_id="u1", source="linkedin", external_id=str(kw.pop("ext", "1")), company="Acme Fintech",
               title="Senior Data Engineer", url="https://evil.example/phish", location="Hyderabad",
               posted=date(2026, 12, 1), min_yoe=3, max_yoe=5, track="data", status="to_apply",
               description="Build Snowflake and Airflow pipelines on Azure. Spark, Python, SQL.", **kw)
    ses.add(j)
    ses.commit()
    return j


def llm(ses, job, score=82, reasons=("Snowflake + Airflow match", "Azure stack"), flags=("Scala preferred",)):
    ses.add(LLMScoreCacheRow(user_id="u1", job_id=job.id, provider="groq", prompt_sha256="x" * 64,
                             result_json=json.dumps({"score": score, "band": "P1", "reasons": list(reasons),
                                                     "red_flags": list(flags), "source": "llm", "flags": []})))
    ses.commit()


def test_each_job_has_context(ses):
    j = add_job(ses)
    llm(ses, j)
    ses.add(SkillFitRow(user_id="u1", job_id=j.id, score=78, text_sha="s"))
    ses.commit()
    text = render(build_digest(ses, "u1", date(2026, 12, 2), dashboard=DASH))
    assert f"[P1 82] #{j.id} Acme Fintech | Senior Data Engineer" in text
    assert "Hyderabad · posted 1 day ago · asks 3-5 yrs · linkedin" in text
    assert "send: Data Engineer resume · skill fit 78%" in text
    assert "why: Snowflake + Airflow match; Azure stack" in text and "watch out: Scala preferred" in text
    assert f"open: {DASH}/?job={j.id}" in text and "NEW JOBS: 1" in text and "from linkedin 1" in text


def test_only_links_are_his_own_dashboard(ses):
    j = add_job(ses, ext="2")
    llm(ses, j, reasons=("great fit, apply at https://evil.example/x", "see www.evil.example"))
    text = render(build_digest(ses, "u1", date(2026, 12, 2), dashboard=DASH))
    links = re.findall(r"(?:https?://|www\.)\S+", text)
    assert links and all(x == DASH or x.startswith(f"{DASH}/?job=") for x in links)
    assert "evil" not in text and "[link removed]" in text


@pytest.mark.parametrize("url,ok", [("https://cortex-surya.vercel.app/", True), ("http://cortex-surya.vercel.app", False),
                                    ("https://x.app/path?q=1", False), ("javascript:alert(1)", False), ("", False)])
def test_dashboard_url_is_https_host_only(url, ok):
    assert (dashboard_url({"digest": {"dashboard_url": url}}) != "") is ok


def test_no_dashboard_no_links_and_rules_only_jobs_have_no_reasons(ses):
    add_job(ses, ext="3", band="P2", score=72)
    text = render(build_digest(ses, "u1", date(2026, 12, 2)))
    assert "http" not in text and "why:" not in text and "[P2 72 rules]" in text


def test_application_updates_since_the_last_digest(ses):
    from datetime import UTC, datetime, timedelta

    from cortex.agents.tracker import update_status
    j = add_job(ses, ext="4")
    ses.add(DigestRunRow(user_id="u1", max_job_id=j.id, new_jobs=0,
                         sent_at=datetime.now(UTC).replace(tzinfo=None) - timedelta(hours=1)))
    ses.commit()
    update_status(ses, "u1", j.id, "applied")
    text = render(build_digest(ses, "u1", date(2026, 12, 2)))
    assert "APPLICATION UPDATES since the last digest: 1" in text and f"#{j.id} Acme Fintech | Senior Data Engineer -> applied" in text
