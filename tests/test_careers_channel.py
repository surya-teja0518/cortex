"""Discover on LinkedIn/Naukri, apply on the company's own careers site (2026-12-02)."""
from datetime import date

import httpx
import pytest

from cortex.daily import public_notes
from cortex.db.schema import CareerSiteRow, JobChannelRow, JobRow, get_session
from cortex.review import review_queue
from cortex.sources.apify import parse_linkedin
from cortex.sources.careers import (
    channels_for,
    company_key,
    discover,
    discovered_boards,
    link_careers,
    probe_company,
    record_apply_types,
    response_by_channel,
    safe_careers_url,
    set_applied_via,
    title_match,
)

TODAY = date(2026, 12, 2)


@pytest.fixture
def ses(tmp_path):
    return get_session(f"sqlite:///{tmp_path}/c.db")


def job(ses, source, ext, company, title, **kw):
    r = JobRow(user_id="u1", source=source, external_id=ext, company=company, title=title, status="to_apply",
               score=70, band="P2", score_reasons="[]", date_added=TODAY, **kw)
    ses.add(r)
    ses.commit()
    return r


def fake_boards(boards: dict):
    """slug -> ('greenhouse', name) | ('lever', n_jobs) | ('ashby', n_jobs). Everything else 404."""
    calls = []

    def h(req: httpx.Request):
        calls.append(str(req.url))
        host, slug = req.url.host, req.url.path.rstrip("/").rsplit("/", 1)[-1]
        kind, val = boards.get(slug, (None, None))
        if host == "boards-api.greenhouse.io" and kind == "greenhouse":
            return httpx.Response(200, json={"name": val})
        if host == "api.lever.co" and kind == "lever":
            return httpx.Response(200, json=[{"id": "x"}] * val)
        if host == "api.ashbyhq.com" and kind == "ashby":
            return httpx.Response(200, json={"jobs": [{"id": "x"}] * val})
        return httpx.Response(404)
    return httpx.Client(transport=httpx.MockTransport(h)), calls


def test_company_key_and_title_match():
    assert company_key("Adobe India Pvt. Ltd.") == "adobe" == company_key("ADOBE")
    assert company_key("Accenture in India") == "accenture"
    assert company_key("Morgan Stanley") == "morgan stanley"
    assert title_match("Senior Data Engineer - Hyderabad", "Senior Data Engineer") == 1.0
    assert title_match("Data Engineer", "Oracle Database Administrator") < 0.3


def test_probe_verifies_before_trusting_a_slug():
    client, _ = fake_boards({"databricks": ("greenhouse", "Databricks"), "acme": ("greenhouse", "Some Other Co"),
                             "plaid": ("lever", 3), "emptyco": ("lever", 0), "ramp": ("ashby", 2)})
    assert probe_company(client, "Databricks", []) == {"ats": "greenhouse", "board": "databricks"}
    assert probe_company(client, "Acme", []) is None                    # slug answered, but it's another company
    assert probe_company(client, "Plaid", []) == {"ats": "lever", "board": "plaid"}
    assert probe_company(client, "EmptyCo", []) is None                 # empty board = can't verify
    assert probe_company(client, "Ramp", []) == {"ats": "ashby", "board": "ramp"}
    wd = [{"company": "Wells Fargo", "tenant": "wellsfargo", "host": "wd1", "site": "WF_External_Careers"}]
    assert probe_company(client, "Wells Fargo", wd)["ats"] == "workday"   # curated list, no request needed


def test_discover_probes_frequent_companies_once_and_skips_configured(ses):
    for i in range(3):
        job(ses, "linkedin", f"d{i}", "Databricks", "Data Engineer")
        job(ses, "linkedin", f"n{i}", "Nobody Inc", "Data Engineer")
        job(ses, "linkedin", f"a{i}", "Adobe", "Data Engineer")
    job(ses, "linkedin", "once", "Plaid", "Data Engineer")              # seen once: below min_postings
    cfg = {"sources": {"careers": {"min_postings": 2}, "ats": {"boards": [{"ats": "workday", "company": "Adobe"}]}}}
    client, calls = fake_boards({"databricks": ("greenhouse", "Databricks"), "plaid": ("lever", 3)})
    r = discover(ses, cfg, "u1", client=client, today=TODAY, sleep=lambda s: None)
    assert r == {"probed": 2, "found": 1}
    assert not any("adobe" in c or "plaid" in c for c in calls)
    rows = {x.company_key: x.status for x in ses.query(CareerSiteRow)}
    assert rows == {"databricks": "found", "nobody": "none"}
    assert discovered_boards(ses, "u1") == [{"ats": "greenhouse", "company": "Databricks", "board": "databricks"}]
    calls.clear()
    assert discover(ses, cfg, "u1", client=client, today=TODAY, sleep=lambda s: None)["probed"] == 0
    assert calls == []                                                   # 'none' isn't re-probed for 30 days


def test_discover_dry_run_saves_nothing(ses):
    for i in range(2):
        job(ses, "linkedin", f"d{i}", "Databricks", "Data Engineer")
    client, _ = fake_boards({"databricks": ("greenhouse", "Databricks")})
    assert discover(ses, {}, "u1", client=client, today=TODAY, dry_run=True, sleep=lambda s: None)["found"] == 1
    assert ses.query(CareerSiteRow).count() == 0


def test_linkedin_job_linked_to_the_same_posting_on_the_company_site(ses):
    li = job(ses, "linkedin", "111", "Databricks India", "Senior Data Engineer - Bengaluru")
    other = job(ses, "linkedin", "222", "Databricks", "Solutions Architect")
    job(ses, "greenhouse", "databricks:9", "Databricks", "Senior Data Engineer",
        url="https://boards.greenhouse.io/databricks/jobs/9")
    job(ses, "greenhouse", "databricks:8", "Databricks", "Sales Director", url="https://evil.example/x")
    cfg = {"sources": {"ats": {"boards": [{"ats": "greenhouse", "board": "databricks", "company": "Databricks"}]}}}
    assert link_careers(ses, cfg, "u1") == 1
    ch = channels_for(ses, "u1", [li, other])
    assert ch[li.id] == {"apply": "company site", "careers_url": "https://boards.greenhouse.io/databricks/jobs/9"}
    assert ch[other.id]["careers_url"] is None
    assert link_careers(ses, cfg, "u1") == 0                              # already linked: not redone


def test_careers_urls_only_on_known_job_hosts():
    assert safe_careers_url("https://nvidia.wd5.myworkdayjobs.com/NVIDIAExternalCareerSite/job/x")
    assert safe_careers_url("https://jobs.lever.co/plaid/abc")
    for bad in ["https://evil.example/jobs", "http://jobs.lever.co/x", "javascript:alert(1)",
                "https://myworkdayjobs.com.evil.example/x", "https://jobs.lever.co.evil.example/x"]:
        assert safe_careers_url(bad) == "", bad


def test_linkedin_apply_type_recorded_and_easy_apply_ranks_lower(ses):
    p, _ = parse_linkedin({"id": "5", "title": "DE", "companyName": "X", "applyType": "EASY_APPLY"})
    assert p.apply_type == "EASY_APPLY"
    assert parse_linkedin({"id": "6", "title": "DE", "companyName": "X", "applyType": "<b>"})[0].apply_type is None
    easy = job(ses, "linkedin", "1", "Co A", "Data Engineer")
    ext = job(ses, "linkedin", "2", "Co B", "Data Engineer")
    record_apply_types(ses, "u1", {("linkedin", "1"): "EASY_APPLY", ("linkedin", "2"): "EXTERNAL"})
    ses.commit()
    from cortex.agents.batch_score import latest_llm_scores  # noqa: F401 (queue imports it)
    rows = review_queue(ses, "u1", easy_apply_penalty=5)
    assert {r["id"]: r["apply"] for r in rows} == {easy.id: "Easy Apply", ext.id: "company site"}


def test_applied_via_and_response_by_channel(ses):
    a = job(ses, "linkedin", "1", "A", "DE")
    b = job(ses, "linkedin", "2", "B", "DE")
    c = job(ses, "workday", "acme:JR1", "C", "DE")
    a.status, b.status, c.status = "applied", "interview", "shortlisted"
    ses.commit()
    set_applied_via(ses, "u1", a, "easy_apply")
    set_applied_via(ses, "u1", b, "careers")
    with pytest.raises(ValueError):
        set_applied_via(ses, "u1", a, "carrier pigeon")
    assert dict((v, (n, r)) for v, n, r in response_by_channel(ses, "u1")) == \
        {"careers": (2, 2), "easy_apply": (1, 0)}
    assert ses.query(JobChannelRow).count() == 2


def test_public_log_hides_board_names():
    notes = ["fetch: 7 boards, 3 new jobs; failed: workday:nvidia (HTTP 429 (throttled: try later)), "
             "greenhouse:acme (HTTP 404)"]
    assert public_notes(notes) == ["fetch: 7 boards, 3 new jobs; failed: 2 boards"]
