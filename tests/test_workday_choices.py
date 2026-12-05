"""Workday choices + Save and Continue (approved 2026-12-06). The rule that matters most: NEVER Submit."""
import pytest

from cortex.agents.workday import StandardAnswers
from cortex.agents.workday_choices import (
    ChoiceContext,
    Control,
    PageState,
    answer_for,
    decide,
    may_advance,
    pick,
)
from cortex.agents.workday_fill import FieldInfo, build_plan, load_fmap, run
from tests.test_workday import CONTACT, MASTER, TAILORED
from tests.test_workday_fill import ROOT, WD

ANSWERS = StandardAnswers(how_did_you_hear="LinkedIn", notice_period="30 days", requires_sponsorship="No",
                          work_authorization="Yes", gender="Male", extra={"Are you open to working in shifts?": "Yes"})
CTX = ChoiceContext(ANSWERS, country="India", phone_cc="91", company="Bristol Myers Squibb",
                    past_employers=("CGI", "Cognizant Technology Solutions"))


def C(i, kind, key, label, required=True, empty=True, options=()):
    return Control(i, kind, key, label, required, empty, tuple(options))


@pytest.mark.parametrize("ctrl,want", [
    (C(0, "dropdown", "country", "Country*"), "India"),
    (C(1, "search", "countryPhoneCode", "Country Phone Code*"), "India (+91)"),
    (C(2, "dropdown", "phoneType", "Phone Device Type*"), "Mobile"),
    (C(3, "search", "source", "How Did You Hear About Us?*"), "LinkedIn"),
    (C(4, "radio", "candidateIsPreviousWorker", "Have you previously worked for BMS?*"), "No"),
    (C(5, "dropdown", "0497b9", "What is your notice period?*"), "30 days"),
    (C(6, "dropdown", "aa11", "Will you now or in the future require sponsorship?*"), "No"),
    (C(7, "dropdown", "gender", "Gender"), "Male"),
    (C(8, "dropdown", "bb22", "Are you open to working in shifts?*"), "Yes"),
    (C(9, "dropdown", "cc33", "Do you have a relative working at BMS?*"), None),          # no rule: his
    (C(10, "dropdown", "veteranStatus", "Veteran status"), None),                           # answer not saved: his
])
def test_answers_come_only_from_his_files(ctrl, want):
    assert answer_for(ctrl, CTX) == want


def test_previous_worker_is_left_to_him_at_a_former_employer():
    ctx = ChoiceContext(ANSWERS, "India", "91", company="Cognizant", past_employers=CTX.past_employers)
    assert answer_for(C(0, "radio", "candidateIsPreviousWorker", "Have you previously worked for us?*"), ctx) is None


@pytest.mark.parametrize("options,wanted,got", [
    (["India", "Indonesia"], "India", "India"),
    (["India (+91)", "Indonesia (+62)"], "India (+91)", "India (+91)"),
    (["India (+91)", "Indonesia (+62)"], "India", "India (+91)"),
    (["Yes", "No"], "Yes, I am open to it", "Yes"),
    (["Male", "Female", "I do not wish to answer"], "male", "Male"),
    (["LinkedIn", "LinkedIn Ads"], "LinkedIn", "LinkedIn"),           # exact beats prefix
    (["Job board - LinkedIn", "Job board - Naukri"], "LinkedIn", None),  # not clear enough: he picks
    (["Mobile", "Mobile Phone"], "Mobile", "Mobile"),
    (["Home", "Work"], "Mobile", None),
    ([], "Yes", None),
])
def test_pick_only_a_clear_match(options, wanted, got):
    assert pick(options, wanted) == got


def test_decide_skips_answered_and_lists_what_is_left():
    controls = [C(0, "dropdown", "country", "Country*", empty=False),
                C(1, "radio", "candidateIsPreviousWorker", "Have you previously worked for BMS?*", options=("Yes", "No")),
                C(2, "dropdown", "cc33", "Do you have a relative working at BMS?*"),
                C(3, "dropdown", "dd44", "Optional survey", required=False),
                C(4, "radio", "ee55", "What is your notice period?*", options=("Immediate", "60 days"))]  # no clear option
    todo, left = decide(controls, CTX, set())
    assert [(d.index, d.wanted) for d in todo] == [(1, "No")]
    assert left == ["Do you have a relative working at BMS?*", "What is your notice period?*"]


@pytest.mark.parametrize("st,ok", [
    (PageState("current step 1 of 5 My Information", "Save and Continue", 0, 0), True),
    (PageState("current step 4 of 5 Voluntary Disclosures", "Next", 0, 0), True),
    (PageState("current step 5 of 5 Review", "Submit", 0, 0), False),                 # live BMS shape
    (PageState("current step 4 of 5 Self Identify", "Submit", 0, 0), False),          # Submit anywhere: never
    (PageState("current step 5 of 5 Review", "Save and Continue", 0, 0), False),      # Review: never
    (PageState("step 2", "Save and Submit", 0, 0), False),
    (PageState("step 2", "Save and Continue", 1, 0), False),                          # a required field empty
    (PageState("step 2", "Save and Continue", 0, 1), False),                          # an error on the page
    (PageState("step 2", "Apply", 0, 0), False),                                      # unknown button
])
def test_may_advance_never_submits(st, ok):
    assert may_advance(st, set()) is ok


def test_may_advance_once_per_step():
    st = PageState("step 2", "Save and Continue", 0, 0)
    assert may_advance(st, set()) and not may_advance(st, {"step 2"})


class FlowPage:
    """A Workday flow: each step has text fields, controls and a footer button. press_continue moves on."""
    def __init__(self, steps):
        self.steps, self.i, self.closed = steps, 0, False
        self.typed, self.chosen, self.pressed = [], [], []

    def cur(self):
        return self.steps[self.i]

    def url(self):
        return WD

    def is_open(self):
        return not self.closed

    def fields(self):
        return [f for f in self.cur()["fields"] if (self.i, f.index) not in {(s, i) for s, i, _ in self.typed}]

    def type_into(self, i, v):
        self.typed.append((self.i, i, v))

    def attach(self, i, p):
        pass

    def controls(self):
        done = {(s, i) for s, i, _ in self.chosen}
        return [c for c in self.cur()["controls"] if (self.i, c.index) not in done]

    def choose(self, i, kind, wanted):
        self.chosen.append((self.i, i, wanted))
        return True

    def state(self):
        left = len([c for c in self.controls() if c.required and answer_for(c, CTX) is None])
        return PageState(self.cur()["step"], self.cur()["button"], left, 0)

    def press_continue(self):
        assert "submit" not in self.cur()["button"].casefold(), "pressed Submit"
        self.pressed.append(self.cur()["step"])
        self.i = min(self.i + 1, len(self.steps) - 1)
        return True


def test_flow_fills_continues_and_stops_on_review():
    plan = build_plan(MASTER, TAILORED, CONTACT, ANSWERS, None)
    steps = [
        {"step": "current step 1 of 4 My Information", "button": "Save and Continue",
         "fields": [FieldInfo(0, "", "text", True, (), "", "legalName--firstName")],
         "controls": [C(0, "dropdown", "country", "Country*"), C(1, "search", "source", "How Did You Hear About Us?*")]},
        {"step": "current step 2 of 4 Application Questions", "button": "Save and Continue", "fields": [],
         "controls": [C(0, "dropdown", "cc33", "Do you have a relative working at BMS?*")]},   # his to answer
        {"step": "current step 4 of 4 Review", "button": "Submit", "fields": [], "controls": []},
    ]
    page = FlowPage(steps)
    told = []
    rounds = {"n": 0}

    def tick(_):
        rounds["n"] += 1
        if rounds["n"] == 8:                     # he answers the relative question himself
            steps[1]["controls"] = []
        if rounds["n"] > 14:
            page.closed = True
    st = run(page, plan, load_fmap(ROOT / "workday_fields.yaml"), sleep=tick,
             choices=CTX, on_left=lambda step, labels: told.append((step, labels)))
    assert [v for _, _, v in page.typed] == ["Alex"]
    assert [w for _, _, w in page.chosen] == ["India", "LinkedIn"]
    assert told == [("current step 2 of 4 Application Questions", ["Do you have a relative working at BMS?*"])]
    assert page.pressed == ["current step 1 of 4 My Information", "current step 2 of 4 Application Questions"]
    assert page.cur()["step"].endswith("Review") and st.advanced == 2      # stopped on Review: Submit is his


def test_type_only_mode_never_clicks():
    plan = build_plan(MASTER, TAILORED, CONTACT, ANSWERS, None)
    page = FlowPage([{"step": "s1", "button": "Save and Continue", "fields": [],
                      "controls": [C(0, "dropdown", "country", "Country*")]}])
    n = {"r": 0}

    def tick(_):
        n["r"] += 1
        page.closed = n["r"] > 4
    run(page, plan, load_fmap(ROOT / "workday_fields.yaml"), sleep=tick)           # choices=None
    assert page.chosen == [] and page.pressed == []
