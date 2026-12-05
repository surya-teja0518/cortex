"""Playwright adapter for the Workday fill helper (agents/workday_fill.py holds every decision).

Local only, headed (he sees and drives the browser), throwaway profile: no cookies or passwords are saved.
Install once on the Mac:  pip install -e ".[workday]" && python -m playwright install chromium
"""
import time

from cortex.agents.workday_choices import Control, PageState, pick
from cortex.agents.workday_fill import FieldInfo

_COLLECT = """() => Array.from(document.querySelectorAll('input, textarea')).map((el, i) => {
  const anc = []; let p = el.parentElement;
  while (p && anc.length < 15) { const a = p.getAttribute('data-automation-id'); if (a) anc.push(a); p = p.parentElement; }
  let kind = el.tagName === 'TEXTAREA' ? 'textarea' : (el.type || 'text').toLowerCase();
  if (kind === 'email' || kind === 'tel' || kind === 'search') kind = 'text';
  if (!['text', 'textarea', 'file', 'password'].includes(kind)) kind = 'other';
  const visible = !!(el.offsetWidth || el.offsetHeight || el.getClientRects().length);
  const usable = kind === 'file' || (visible && !el.disabled && !el.readOnly);
  const label = (el.labels && el.labels[0] ? el.labels[0].innerText : el.getAttribute('aria-label') || '').trim();
  return {i, aid: el.getAttribute('data-automation-id') || '', kind: usable ? kind : 'other',
          empty: !el.value, anc, label, name: el.getAttribute('name') || ''};
})"""

_STILL_EMPTY = "(el) => !el.value"

# Questions on the page (dropdown buttons, radio groups, search prompts, question text boxes), grouped by their
# formField container. Shapes from BMS's live Workday (2026-12-06). Labels and answered-or-not only, never values.
# Each control is tagged data-cortex-c=<n> so choose() can find it again.
_CONTROLS = r"""() => {
  const out = []; let n = 0;
  document.querySelectorAll('[data-cortex-c]').forEach(e => e.removeAttribute('data-cortex-c'));
  document.querySelectorAll('[data-automation-id^="formField-"]').forEach(ff => {
    if (!ff.offsetParent) return;
    const key = ff.getAttribute('data-automation-id').slice('formField-'.length);
    const lab = ff.querySelector('label, legend');
    const label = ((lab && lab.innerText) || '').replace(/\s+/g, ' ').trim().slice(0, 160);
    const required = /\*/.test(label) || !!ff.querySelector('[aria-required="true"], [required]');
    const tag = (el, kind, empty, options) => { el.setAttribute('data-cortex-c', n);
      out.push({i: n++, kind, key, label, required, empty, options: options || []}); };
    const dd = ff.querySelector('button[aria-haspopup="listbox"]');
    const radios = ff.querySelectorAll('input[type="radio"]');
    const search = ff.querySelector('input[data-automation-id="searchBox"]');
    const box = ff.querySelector('input[type="text"]:not([data-automation-id="searchBox"]), textarea');
    if (dd) { const t = dd.innerText.trim(); tag(dd, 'dropdown', !t || /^select one$/i.test(t)); }
    else if (radios.length) {
      const opts = Array.from(radios).map(r => ((r.labels && r.labels[0] && r.labels[0].innerText) ||
                                                r.getAttribute('aria-label') || '').trim());
      tag(ff, 'radio', !Array.from(radios).some(r => r.checked), opts);
    } else if (search) {
      tag(search, 'search', !ff.querySelector('[data-automation-id="selectedItem"], [data-automation-id="selectedItemList"] li'));
    } else if (box && box.getAttribute('name') && /^[0-9a-f]{20,}$/.test(box.getAttribute('name'))) {
      tag(box, 'text', !box.value);            // application-question text box (Workday names these with a hash)
    }
  });
  return out;
}"""

_STATE = r"""() => {
  const t = (s) => { const e = document.querySelector(s); return e ? e.innerText.replace(/\s+/g, ' ').trim() : ''; };
  let empty = 0;
  document.querySelectorAll('[data-automation-id^="formField-"]').forEach(ff => {
    if (!ff.offsetParent) return;
    const lab = ff.querySelector('label, legend');
    if (!lab || !/\*/.test(lab.innerText)) return;
    const dd = ff.querySelector('button[aria-haspopup="listbox"]');
    const radios = ff.querySelectorAll('input[type="radio"]');
    const search = ff.querySelector('input[data-automation-id="searchBox"]');
    const box = ff.querySelector('input[type="text"], textarea');
    const file = ff.querySelector('input[type="file"]');
    if (dd) { if (/^(select one)?$/i.test(dd.innerText.trim())) empty++; }
    else if (radios.length) { if (!Array.from(radios).some(r => r.checked)) empty++; }
    else if (search) { if (!ff.querySelector('[data-automation-id="selectedItem"], [data-automation-id="selectedItemList"] li')) empty++; }
    else if (file) { if (!ff.querySelector('[data-automation-id="delete-file"], [data-automation-id="file-upload-item"]')) empty++; }
    else if (box && !box.value) empty++;
  });
  const errors = Array.from(document.querySelectorAll('[data-automation-id="errorMessage"], [role="alert"]'))
                      .filter(e => e.offsetParent && e.innerText.trim()).length;
  return {step: t('[data-automation-id="progressBarActiveStep"]'), button: t('[data-automation-id="pageFooterNextButton"]'),
          empty, errors};
}"""

_OPTIONS = """() => Array.from(document.querySelectorAll('[role="option"], [data-automation-id="promptOption"]'))
  .filter(e => e.offsetParent).map(e => e.innerText.replace(/\\s+/g, ' ').trim())"""


class PlaywrightPage:
    def __init__(self, context):
        self._ctx = context

    def _page(self):
        pages = [p for p in self._ctx.pages if not p.is_closed()]
        return pages[-1] if pages else None

    def is_open(self) -> bool:
        return self._page() is not None

    def url(self) -> str:
        p = self._page()
        return p.url if p else ""

    def fields(self) -> list[FieldInfo]:
        p = self._page()
        if p is None:
            return []
        try:
            raw = p.evaluate(_COLLECT)
        except Exception:  # noqa: BLE001 — page navigating mid-read: just try again next round
            return []
        return [FieldInfo(r["i"], r["aid"], r["kind"], r["empty"], tuple(r["anc"]), r["label"], r.get("name", ""))
                for r in raw]

    def _el(self, index: int):
        return self._page().locator("input, textarea").nth(index)

    def type_into(self, index: int, value: str) -> None:
        el = self._el(index)
        if el.evaluate(_STILL_EMPTY):            # the DOM may have changed since fields(): never overwrite
            el.fill(value)

    def attach(self, index: int, path: str) -> None:
        self._el(index).set_input_files(path)

    # ----- choices (approved 2026-12-06): never Submit, see agents/workday_choices.py -----

    def controls(self) -> list[Control]:
        p = self._page()
        if p is None:
            return []
        try:
            raw = p.evaluate(_CONTROLS)
        except Exception:  # noqa: BLE001 — navigating mid-read
            return []
        return [Control(r["i"], r["kind"], r["key"], r["label"], r["required"], r["empty"], tuple(r["options"]))
                for r in raw]

    def _options(self, p) -> list[str]:
        time.sleep(0.6)
        return p.evaluate(_OPTIONS)

    def _click_option(self, p, text: str) -> None:
        p.locator('[role="option"]:visible, [data-automation-id="promptOption"]:visible').filter(
            has_text=text).first.click()

    def choose(self, index: int, kind: str, wanted: str) -> bool:
        """Pick the option that means `wanted`. False (and the popup closed) when no option matches clearly."""
        p = self._page()
        el = p.locator(f'[data-cortex-c="{index}"]')
        el.wait_for(state="attached", timeout=3000)     # stale handle -> raises fast; run() retries next check
        if kind == "text":
            if el.evaluate(_STILL_EMPTY):
                el.fill(wanted)
            return True
        if kind == "radio":
            for r in el.locator('input[type="radio"]').all():
                lab = r.evaluate("(e) => ((e.labels && e.labels[0] && e.labels[0].innerText) || "
                                 "e.getAttribute('aria-label') || '').trim()")
                if lab and lab == pick([lab], wanted):
                    r.check()
                    return True
            return False
        if kind == "dropdown":
            el.click()
        else:                                    # search prompt: type the first words, Workday filters the list
            el.click()
            el.fill(wanted.split("(")[0].split()[0] if wanted.split("(")[0].split() else wanted)  # first word
            el.press("Enter")
        choice = pick(self._options(p), wanted)
        if choice is None:
            p.keyboard.press("Escape")
            return False
        self._click_option(p, choice)
        return True

    def state(self) -> PageState:
        p = self._page()
        try:
            r = p.evaluate(_STATE)
        except Exception:  # noqa: BLE001
            return PageState("", "", 1, 0)      # unknown page: never advance
        return PageState(r["step"], r["button"], r["empty"], r["errors"])

    def press_continue(self) -> bool:
        """Presses the footer button ONLY if its text, read again now, is Save and Continue / Next / Continue."""
        p = self._page()
        btn = p.locator('[data-automation-id="pageFooterNextButton"]')
        text = " ".join(btn.inner_text().split()).casefold()
        if "submit" in text or text not in ("save and continue", "next", "continue"):
            return False
        btn.click()
        return True


def open_browser(start_url: str | None):
    """Returns (playwright, browser, PlaywrightPage). Caller closes them."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as e:
        raise RuntimeError('Playwright missing: pip install -e ".[workday]" && python -m playwright install chromium') \
            from e
    pw = sync_playwright().start()
    browser = pw.chromium.launch(headless=False)
    ctx = browser.new_context()                  # throwaway: nothing persists after you close it
    page = ctx.new_page()
    if start_url:
        page.goto(start_url)
    return pw, browser, PlaywrightPage(ctx)
