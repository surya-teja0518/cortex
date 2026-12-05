"""Workday choices: which option to pick in dropdowns, radio groups and search prompts, which application
questions to answer, and when CORTEX may press "Save and Continue". Pure decisions: no browser in here.

Approved by Surya on 2026-12-06 (AGENTS.md, WORKDAY FILL): on Workday pages he opened and logged into himself,
CORTEX may pick dropdown / radio / search options and press Save and Continue. Enforced here and in the adapter:
- NEVER Submit. A button is pressed only when its text is exactly Save and Continue / Next / Continue, the
  current step is not Review, and the text does not contain "submit" (Workday's Submit is the SAME button as
  Save and Continue, only its text changes: seen live on BMS, 2026-12-06). The adapter re-reads the text at
  click time.
- Only on a page with no empty required field and no error message, and at most once per page: if the page
  doesn't move (validation error), it stops and leaves that page to him.
- Answers come ONLY from contact.yaml, answers.yaml and the master resume (past employers). No guessing, no
  LLM: a question with no rule, or an answer that matches no option exactly enough, is left for him and listed.
- Never ticks checkboxes (terms, consent, declarations, "preferred name"): those are his to tick.
- Never changes a field that already has a value, and never re-picks one he changed.
"""
import re
from dataclasses import dataclass

from cortex.agents.workday import StandardAnswers

ADVANCE_TEXTS = {"save and continue", "next", "continue"}


@dataclass(frozen=True)
class Control:
    """One question on the page, as the adapter reports it. No values: only whether it is answered."""
    index: int
    kind: str                       # dropdown | radio | search | text
    key: str                        # Workday's formField id without the 'formField-' prefix ('' if none)
    label: str
    required: bool
    empty: bool
    options: tuple[str, ...] = ()   # radio labels (dropdown / search options are only known once opened)


@dataclass(frozen=True)
class ChoiceContext:
    answers: StandardAnswers | None
    country: str = ""               # "India", from contact.yaml location ("Hyderabad, India")
    phone_cc: str = ""              # "91", from contact.yaml phone ("+91 ...")
    company: str = ""               # the employer of THIS application
    past_employers: tuple[str, ...] = ()


def _norm(s: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9+]+", " ", (s or "").casefold()).split())


def _ans(ctx: ChoiceContext, name: str) -> str | None:
    v = getattr(ctx.answers, name, None) if ctx.answers else None
    return " ".join(str(v).split()) if v not in (None, "") else None


def _previous_worker(ctx: ChoiceContext) -> str | None:
    """'No' unless this company is one he worked for: then it's his to answer."""
    c = _norm(ctx.company)
    if not c:
        return None
    for e in ctx.past_employers:
        e = _norm(e)
        if e and (e in c or c in e):
            return None
    return "No"


# (pattern on 'key label', where the answer comes from). First match wins; order matters (country before phone code).
_RULES: list[tuple[re.Pattern, callable]] = [
    (re.compile(r"countryphonecode|country phone code"), lambda c: f"{c.country} (+{c.phone_cc})"
     if c.country and c.phone_cc else None),
    (re.compile(r"^country\b|^\S*\bcountry\b(?!.*(code|phone))"), lambda c: c.country or None),
    (re.compile(r"phonetype|phone device type"), lambda c: "Mobile"),
    (re.compile(r"\bsource\b|how did you hear"), lambda c: _ans(c, "how_did_you_hear")),
    (re.compile(r"previousworker|previously (worked|been employed)|former employee|worked for .* before"),
     _previous_worker),
    (re.compile(r"notice period"), lambda c: _ans(c, "notice_period")),
    (re.compile(r"relocat"), lambda c: _ans(c, "willing_to_relocate")),
    (re.compile(r"sponsor"), lambda c: _ans(c, "requires_sponsorship")),
    (re.compile(r"authori[sz]ed to work|work authori[sz]ation|legally (eligible|permitted)"),
     lambda c: _ans(c, "work_authorization")),
    (re.compile(r"expected (ctc|compensation|salary)"), lambda c: _ans(c, "expected_ctc")),
    (re.compile(r"current (ctc|compensation|salary)"), lambda c: _ans(c, "current_ctc")),
    (re.compile(r"years of (total |relevant )?experience|total experience"), lambda c: _ans(c, "total_experience")),
    (re.compile(r"earliest start|start date|date of joining|when can you join"),
     lambda c: _ans(c, "earliest_start_date")),
    (re.compile(r"preferred (work )?location"), lambda c: _ans(c, "preferred_locations")),
    (re.compile(r"current location"), lambda c: _ans(c, "current_location")),
    (re.compile(r"\bgender\b"), lambda c: _ans(c, "gender")),
    (re.compile(r"veteran"), lambda c: _ans(c, "veteran_status")),
    (re.compile(r"disabilit"), lambda c: _ans(c, "disability_status")),
]


def answer_for(ctrl: Control, ctx: ChoiceContext) -> str | None:
    text = f"{ctrl.key} {ctrl.label}".casefold()
    for pat, get in _RULES:
        if pat.search(text):
            return get(ctx)
    extra = (ctx.answers.extra if ctx.answers else {}) or {}
    lab = _norm(ctrl.label)
    for q, a in extra.items():          # his own recurring questions, matched by their wording
        if _norm(q) and _norm(q) in lab and a:
            return " ".join(str(a).split())
    return None


def pick(options: list[str] | tuple[str, ...], wanted: str) -> str | None:
    """The ONE option that means `wanted`, else None (then he picks). Exact text first; then a unique option
    starting with it ("India" -> "India (+91)"); then a unique option the answer starts with ("Yes, I am" -> "Yes")."""
    w = _norm(wanted)
    if not w:
        return None
    opts = [o for o in options if _norm(o)]
    for test in (lambda o: _norm(o) == w,
                 lambda o: _norm(o).startswith(w + " ") or _norm(o).startswith(w),
                 lambda o: w.startswith(_norm(o) + " ")):
        hits = [o for o in opts if test(o)]
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            return None
    return None


@dataclass
class Decision:
    index: int
    kind: str
    wanted: str
    key: tuple


def decide(controls: list[Control], ctx: ChoiceContext, done: set) -> tuple[list[Decision], list[str]]:
    """(what to answer, labels of required questions left for him). Answered or already-tried ones are skipped."""
    todo, left = [], []
    for c in controls:
        key = ("choice", c.key or _norm(c.label))
        if not c.empty or key in done:
            continue
        wanted = answer_for(c, ctx)
        if wanted and c.kind == "radio" and not pick(c.options, wanted):
            wanted = None
        if wanted:
            todo.append(Decision(c.index, c.kind, wanted, key))
        elif c.required:
            left.append(c.label or c.key or "(unlabelled question)")
    return todo, left


@dataclass(frozen=True)
class PageState:
    step: str                       # Workday's progress-bar text, e.g. "current step 2 of 5 My Experience"
    button: str                     # the footer's main button text
    empty_required: int             # required inputs / questions still empty
    errors: int                     # visible error messages


def may_advance(st: PageState, tried: set) -> bool:
    b = _norm(st.button)
    return (b in ADVANCE_TEXTS and "submit" not in b and "review" not in _norm(st.step)
            and st.empty_required == 0 and st.errors == 0 and st.step not in tried)

