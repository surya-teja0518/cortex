"""Workday careers source (2026-12-02). Shapes follow NVIDIA's live site, checked that day."""
import json
from datetime import date

import httpx
import pytest

from cortex.db.schema import JobRow, get_session
from cortex.sources.ats import FetchError, fetch_all
from cortex.sources.workday import fetch_site, parse_posted, site_base

TODAY = date(2026, 12, 2)
FILTERS = {"title_include": ["data", "database", "dba"], "title_exclude": ["lead", "manager"],
           "locations": ["india", "hyderabad", "bengaluru", "pune"]}
BASE = "https://acme.wd5.myworkdayjobs.com/wday/cxs/acme/AcmeCareers"


def post(rid, title, loc, posted="Posted 2 Days Ago"):
    return {"title": title, "locationsText": loc, "postedOn": posted, "bulletFields": [rid],
            "externalPath": f"/job/{loc.split(',')[0].replace(' ', '-')}/{title.replace(' ', '-')}_{rid}"}


class FakeWorkday:
    def __init__(self, postings, details=None, throttle_first=0, total=None):
        self.postings, self.details, self.throttle, self.total = postings, details or {}, throttle_first, total
        self.calls = []

    def handler(self, req: httpx.Request):
        self.calls.append((req.method, req.url.path))
        if self.throttle:
            self.throttle -= 1
            return httpx.Response(429, headers={"retry-after": "7"})
        if req.method == "POST":
            body = json.loads(req.content)
            page = self.postings[body["offset"]: body["offset"] + body["limit"]]
            return httpx.Response(200, json={"total": self.total or len(self.postings), "jobPostings": page})
        rid = req.url.path.rsplit("_", 1)[-1]
        return httpx.Response(200, json={"jobPostingInfo": self.details.get(rid, {})})

    def client(self):
        return httpx.Client(transport=httpx.MockTransport(self.handler))


def run(fake, known=(), **kw):
    slept = []
    out = fetch_site(fake.client(), "acme", "wd5", "AcmeCareers", searches=["data engineer"], filters=FILTERS,
                     known=set(known), today=TODAY, sleep=slept.append, **kw)
    return out, slept


def test_site_base_is_validated():
    assert site_base("acme", "wd5", "AcmeCareers") == BASE
    for bad in [("acme.evil.com/x", "wd5", "S"), ("acme", "wd5.evil", "S"), ("acme", "wd5", "../x"), ("", "wd1", "S")]:
        with pytest.raises(ValueError):
            site_base(*bad)


@pytest.mark.parametrize("text,want", [("Posted Today", TODAY), ("Posted Yesterday", date(2026, 12, 1)),
                                       ("Posted 7 Days Ago", date(2026, 11, 25)), ("Posted 30+ Days Ago", date(2026, 11, 2)),
                                       ("whenever", None)])
def test_posted_text(text, want):
    assert parse_posted(text, TODAY) == want


def test_keeps_relevant_india_jobs_with_details_and_polite_delays():
    fake = FakeWorkday([post("JR1", "Data Engineer", "India, Hyderabad"),
                        post("JR2", "Senior Data Engineer", "US, CA, Santa Clara"),     # not India
                        post("JR3", "Data Engineering Manager", "India, Pune"),         # excluded title
                        post("JR4", "Database Administrator", "3 Locations"),            # resolved via detail
                        post("JR5", "Data Analyst", "2 Locations")],                      # detail: not India
                       details={"JR1": {"location": "India, Hyderabad", "jobDescription": "<p>Spark &amp; <b>Kafka</b></p>",
                                        "startDate": "2026-11-30",
                                        "externalUrl": "https://acme.wd5.myworkdayjobs.com/AcmeCareers/job/x_JR1"},
                                "JR4": {"location": "US, Austin", "additionalLocations": ["India, Bengaluru"]},
                                "JR5": {"location": "Germany, Berlin", "additionalLocations": ["France, Paris"]}})
    (posts, live, complete), slept = run(fake)
    assert [p.external_id for p in posts] == ["JR1", "JR4"] and live == {"JR1", "JR2", "JR3", "JR4", "JR5"} and complete
    jr1 = posts[0]
    assert jr1.description == "Spark & Kafka" and jr1.posted == date(2026, 11, 30)
    assert jr1.url == "https://acme.wd5.myworkdayjobs.com/AcmeCareers/job/x_JR1"
    assert posts[1].location == "US, Austin; India, Bengaluru"
    assert slept and all(s == 4.0 for s in slept)                      # >= 4 s between requests to the site


def test_known_jobs_are_live_but_not_refetched():
    fake = FakeWorkday([post("JR1", "Data Engineer", "India, Hyderabad")])
    (posts, live, _), _ = run(fake, known={"JR1"})
    assert posts == [] and live == {"JR1"} and [m for m, _ in fake.calls] == ["POST"]


def test_known_jobs_without_a_description_get_one_from_the_leftover_detail_budget():
    fake = FakeWorkday([post("JR1", "Data Engineer", "India, Hyderabad"),       # known, has a description
                        post("JR2", "Data Engineer", "India, Pune"),            # known, no description
                        post("JR3", "Database Engineer", "India, Pune"),        # known, no description, detail empty
                        post("JR4", "Data Analyst", "India, Pune")],            # new
                       details={"JR2": {"location": "India, Pune", "jobDescription": "Airflow"},
                                "JR4": {"location": "India, Pune", "jobDescription": "SQL"}})
    (posts, live, _), _ = run(fake, known={"JR1", "JR2", "JR3"}, need_detail={"JR2", "JR3"})
    assert [(p.external_id, p.description) for p in posts] == [("JR4", "SQL"), ("JR2", "Airflow")]
    assert live == {"JR1", "JR2", "JR3", "JR4"}
    assert ("GET", "/wday/cxs/acme/AcmeCareers/job/India/Data-Engineer_JR1") not in fake.calls
    # new postings use the budget first: with room for one detail, no backfill happens
    (posts, _, _), _ = run(FakeWorkday(fake.postings, fake.details), known={"JR2"}, need_detail={"JR2"}, max_details=1)
    assert [p.external_id for p in posts] == ["JR1", "JR3", "JR4"]


def test_fetch_all_fills_a_missing_description_on_a_later_run(tmp_path):
    ses = get_session(f"sqlite:///{tmp_path}/w.db")
    from cortex.core.config import load_config
    cfg = load_config()
    cfg["sources"] = {"ats": {"filters": FILTERS, "workday": {"searches": ["data engineer"], "max_details": 0},
                              "boards": [{"ats": "workday", "tenant": "acme", "host": "wd5", "site": "AcmeCareers",
                                          "company": "Acme"}]}}
    fake = FakeWorkday([post("JR1", "Data Engineer", "India, Hyderabad")],
                       details={"JR1": {"location": "India, Hyderabad", "jobDescription": "Spark, Python, SQL"}})
    fetch_all(ses, cfg, "u1", client=fake.client(), today=TODAY, wd_sleep=lambda s: None)
    row = ses.query(JobRow).one()
    assert not row.description
    cfg["sources"]["ats"]["workday"]["max_details"] = 15
    [r] = fetch_all(ses, cfg, "u1", client=fake.client(), today=TODAY, wd_sleep=lambda s: None)
    assert (r.inserted, r.updated) == (0, 1) and ses.get(JobRow, row.id).description == "Spark, Python, SQL"
    # a job he acted on is left alone
    ses.get(JobRow, row.id).description, ses.get(JobRow, row.id).status = "", "applied"
    ses.commit()
    [r] = fetch_all(ses, cfg, "u1", client=fake.client(), today=TODAY, wd_sleep=lambda s: None)
    assert r.updated == 0 and ses.get(JobRow, row.id).status == "applied"


def test_429_waits_then_retries_and_a_second_429_stops_the_site():
    fake = FakeWorkday([post("JR1", "Data Engineer", "India, Pune")], throttle_first=1)
    (posts, _, _), slept = run(fake)
    assert [p.external_id for p in posts] == ["JR1"] and 7.0 in slept
    with pytest.raises(FetchError, match="429"):
        run(FakeWorkday([post("JR1", "Data Engineer", "India, Pune")], throttle_first=2))


def test_foreign_external_url_and_odd_paths_are_not_used():
    p = post("JR1", "Data Engineer", "India, Pune")
    fake = FakeWorkday([p], details={"JR1": {"location": "India, Pune", "externalUrl": "https://evil.example/phish"}})
    (posts, _, _), _ = run(fake)
    assert posts[0].url.startswith("https://acme.wd5.myworkdayjobs.com/AcmeCareers/job/")
    bad = dict(p, externalPath="/../../admin")
    (posts, _, _), _ = run(FakeWorkday([bad]))
    assert posts[0].url == "" and ("GET", "/wday/cxs/acme/AcmeCareers/../../admin") not in FakeWorkday([bad]).calls


def test_hitting_the_page_cap_is_incomplete():
    many = [post(f"JR{i}", "Data Engineer", "India, Pune") for i in range(45)]
    (posts, live, complete), _ = run(FakeWorkday(many, total=200), max_pages=2, max_details=0)
    assert not complete and len(live) == 40


def test_fetch_all_saves_workday_jobs_and_never_closes_on_an_incomplete_search(tmp_path):
    ses = get_session(f"sqlite:///{tmp_path}/w.db")
    from cortex.core.config import load_config
    cfg = load_config()
    cfg["sources"] = {"ats": {"filters": FILTERS, "workday": {"searches": ["data engineer"]},
                              "boards": [{"ats": "workday", "tenant": "acme", "host": "wd5", "site": "AcmeCareers",
                                          "company": "Acme"}]}}
    fake = FakeWorkday([post("JR1", "Data Engineer", "India, Hyderabad")],
                       details={"JR1": {"location": "India, Hyderabad", "jobDescription": "Spark, Python, SQL"}})
    [r] = fetch_all(ses, cfg, "u1", client=fake.client(), today=TODAY, wd_sleep=lambda s: None)
    assert (r.ats, r.board, r.inserted, r.error) == ("workday", "acme", 1, None)
    row = ses.query(JobRow).one()
    assert (row.source, row.external_id, row.company, row.status) == ("workday", "acme:JR1", "Acme", "to_apply")
    # next day the posting is gone, but the search was capped: nothing may be closed
    fake2 = FakeWorkday([post(f"JR{i}", "Data Engineer", "India, Pune") for i in range(2, 70)], total=500)
    fetch_all(ses, cfg, "u1", client=fake2.client(), today=TODAY, wd_sleep=lambda s: None)
    assert ses.get(JobRow, row.id).status == "to_apply"
    # a complete search without it: closed (exact signal from the company's own site)
    fetch_all(ses, cfg, "u1", client=FakeWorkday([post("JR9", "Data Engineer", "India, Pune")]).client(),
              today=TODAY, wd_sleep=lambda s: None)
    assert ses.get(JobRow, row.id).status == "closed"


def test_no_db_transaction_is_open_during_http_calls(tmp_path):
    """Neon kills a connection idle in a transaction for 5 min; a slow Workday site took longer (2026-12-03)."""
    ses = get_session(f"sqlite:///{tmp_path}/t.db")
    from cortex.core.config import load_config
    cfg = load_config()
    board = {"ats": "workday", "tenant": "acme", "host": "wd5", "site": "AcmeCareers", "company": "Acme"}
    cfg["sources"] = {"ats": {"filters": FILTERS, "workday": {"searches": ["data engineer"]},
                              "boards": [board, dict(board, tenant="beta", company="Beta")]}}
    seen = []
    fake = FakeWorkday([post("JR1", "Data Engineer", "India, Hyderabad")],
                       details={"JR1": {"location": "India, Hyderabad", "jobDescription": "Spark"}})
    inner = fake.handler

    def handler(req):
        seen.append(ses.in_transaction())
        return inner(req)
    fake.handler = handler
    res = fetch_all(ses, cfg, "u1", client=fake.client(), today=TODAY, wd_sleep=lambda s: None)
    assert [r.inserted for r in res] == [1, 1] and seen and not any(seen)
    assert ses.query(JobRow).count() == 2                       # board 1's rows were committed before board 2


# ---------- Workday from the Mac, not the cloud (2026-12-04) ----------
def _mixed_cfg():
    from cortex.core.config import load_config
    cfg = load_config()
    wd = {"ats": "workday", "tenant": "acme", "host": "wd5", "site": "AcmeCareers", "company": "Acme"}
    gh = {"ats": "greenhouse", "board": "beta", "company": "Beta"}
    cfg["sources"] = {"ats": {"filters": FILTERS, "workday": {"searches": ["data engineer"]}, "boards": [wd, gh]}}
    return cfg


def test_skipped_here_only_in_github_actions_unless_allowed():
    from cortex.sources.ats import skipped_here
    cfg = _mixed_cfg()
    assert skipped_here(cfg, env={"GITHUB_ACTIONS": "true"}) == ("workday",)
    assert skipped_here(cfg, env={}) == ()                                    # the Mac fetches Workday
    cfg["sources"]["ats"]["workday"]["in_cloud"] = True
    assert skipped_here(cfg, env={"GITHUB_ACTIONS": "true"}) == ()


def test_fetch_all_can_skip_or_keep_only_one_ats_kind(tmp_path):
    ses = get_session(f"sqlite:///{tmp_path}/t.db")
    hosts = []

    def handler(req):
        hosts.append(req.url.host)
        if req.url.host == "boards-api.greenhouse.io":
            return httpx.Response(200, json={"jobs": []})
        return FakeWorkday([]).handler(req)
    client = httpx.Client(transport=httpx.MockTransport(handler))
    res = fetch_all(ses, _mixed_cfg(), "u1", client=client, today=TODAY, wd_sleep=lambda s: None, skip_ats=("workday",))
    assert [r.ats for r in res] == ["greenhouse"] and not any("myworkdayjobs" in h for h in hosts)
    hosts.clear()
    res = fetch_all(ses, _mixed_cfg(), "u1", client=client, today=TODAY, wd_sleep=lambda s: None, ats_only="workday")
    assert [r.ats for r in res] == ["workday"] and all("myworkdayjobs" in h for h in hosts)


def test_workday_launchd_job(tmp_path):
    import plistlib
    from pathlib import PurePosixPath

    from cortex.schedule import install, job_time, plist_dict
    d = plist_dict(PurePosixPath("/Users/s/cortex"), PurePosixPath("/Users/s/cortex/.venv/bin/cortex"), 10, 10, "workday")
    assert d["Label"] == "com.cortex.workday"
    assert d["ProgramArguments"] == ["/Users/s/cortex/.venv/bin/cortex", "fetch", "--ats", "workday"]
    assert d["StandardOutPath"].endswith("data/workday.log")
    assert job_time({}, "workday") == (10, 10)
    assert job_time({"sources": {"ats": {"workday": {"local_time": "09:05"}}}}, "workday") == (9, 5)
    with pytest.raises(ValueError):
        job_time({"sources": {"ats": {"workday": {"local_time": "ten"}}}}, "workday")
    (tmp_path / "repo").mkdir()
    path = install(tmp_path / "repo", tmp_path / "cortex", 10, 10, agents_dir=tmp_path / "agents", job="workday")
    assert path.name == "com.cortex.workday.plist"
    assert plistlib.loads(path.read_bytes())["Label"] == "com.cortex.workday"
