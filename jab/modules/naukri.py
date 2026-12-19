"""Naukri auto-apply bot (Playwright).

Flow: restore session (or password login) -> for each search keyword open the
canonical search-results URL -> walk result pages -> open each eligible job ->
click Apply -> answer the screening chatbot -> count the job only after Naukri
shows its confirmation.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path
from urllib.parse import quote, urlencode, urljoin

from playwright.sync_api import sync_playwright

from .answers import ScreeningAnswerer, load_user_data

NAUKRI = "https://www.naukri.com"
HOMEPAGE_URL = f"{NAUKRI}/mnjuser/homepage"
LOGIN_URL = "https://login.naukri.com/nLogin/Login.php"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
SUCCESS_URL_RE = re.compile(r"naukri\.com/(myapply/(saveApply|thankyou)|apply-workflow)", re.I)
JOB_CARD_SELECTOR = ".srp-jobtuple-wrapper, .cust-job-tuple, .jobTuple"
LOGIN_FIELD_SELECTOR = (
    '#usernameField, input[placeholder="Enter Email ID / Username"], '
    'input[placeholder="Enter your active Email ID / Username"]'
)
PASSWORD_FIELD_SELECTOR = '#passwordField, input[placeholder="Enter Password"], input[placeholder="Enter your password"]'
QUOTA_TEXT_RE = re.compile(r"daily (apply )?limit|reached the (maximum|max) (number of )?appl|apply quota", re.I)
DEBUG_DIR = Path("logs")


def log(message: str) -> None:
    try:
        print(message, flush=True)
    except UnicodeEncodeError:  # e.g. Windows cp1252 console/pipe
        encoding = getattr(sys.stdout, "encoding", None) or "ascii"
        print(message.encode(encoding, "replace").decode(encoding), flush=True)


def is_target_job_title(title: str) -> bool:
    normalized = re.sub(r"[^a-z0-9+#.]+", " ", (title or "").lower()).strip()
    if not normalized:
        return False

    excluded_terms = (
        r"\.net\b",
        r"\bdot\s*net\b",
        r"\bc\s*#",
        r"\bautocad\b",
        r"\bjava\s+full[\s-]*stack\b",
        r"\belectrical\b",
        r"\bconsultant\b",
        r"\bpartnerships?\b",
        r"\bstrateg(y|ic)\b",
        r"\bcontractual\b",
    )
    if any(re.search(term, normalized) for term in excluded_terms):
        return False

    if not re.search(
        r"\b(developer|development|engineer|engineering|programmer|architect|scientist|researcher)\b",
        normalized,
    ):
        return False

    ai_focus = re.search(
        r"\b(ai|a\.i\.|ml|m\.l\.|machine learning|artificial intelligence|"
        r"generative ai|gen ai|agentic ai|llm|large language model|"
        r"langgraph|crewai|autogen|semantic kernel|mcp|a2a|tool calling|"
        r"function calling|dspy|haystack|langsmith|vllm|ollama|tensorrt llm|"
        r"lora|qlora|peft|rlhf|dpo|ragas|deepeval|trulens|llm as a judge|"
        r"gpu inference|knowledge graph rag|graphrag|rag|"
        r"hybrid search|whisper|text to speech|speech to text|guardrails|"
        r"nemo guardrails|llm security|transformers?|transformer models|"
        r"diffusion models|vision language models?|n8n|agentic workflows)\b",
        normalized,
    )
    full_stack_focus = re.search(r"\bfull[\s-]*stack\b", normalized)
    software_engineer_focus = re.search(r"\bsoftware\s+engineer\b", normalized)
    backend_frontend_focus = re.search(r"\b(back\s*end|front\s*end)\b", normalized)
    return bool(ai_focus or full_stack_focus or software_engineer_focus or backend_frontend_focus)


def slugify(value) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(value or "").lower()).strip("-")


def build_search_url(keyword, experience=None, job_age=None, location="", page=1) -> str:
    """Naukri's canonical results URL, e.g.
    /senior-ai-engineer-jobs-2?k=senior%20ai%20engineer&experience=3&jobAge=7
    """
    keyword = (keyword or "").strip()
    slug = slugify(keyword)
    if not slug:
        raise ValueError("search keyword is required")
    path = f"/{slug}-jobs"
    params = {"k": keyword.lower()}
    location = (location or "").strip()
    if location:
        path += f"-in-{slugify(location)}"
        params["l"] = location.lower()
    if page and int(page) > 1:
        path += f"-{int(page)}"
    if experience not in (None, ""):
        params["experience"] = str(experience)
    if job_age not in (None, ""):
        params["jobAge"] = str(job_age)
    return f"{NAUKRI}{path}?{urlencode(params, quote_via=quote)}"


class QuotaReached(Exception):
    """Naukri refused further applications for today."""


class NaukriBot:
    def __init__(
        self,
        email,
        password,
        number=10,
        *,
        headless=False,
        otp=None,
        storage_state_path=None,
        save_storage_state_path=None,
        search_queries=None,
        experience=3,
        location="",
        job_age=7,
        max_pages=3,
        user_data_path=None,
    ):
        self.email = email
        self.password = password
        self.target = int(number)
        self.headless = headless
        self.otp = otp
        self.storage_state_path = storage_state_path
        self.save_storage_state_path = save_storage_state_path or storage_state_path
        self.search_queries = [q.strip() for q in (search_queries or []) if q and q.strip()]
        self.experience = experience
        self.location = location or ""
        self.job_age = job_age
        self.max_pages = max(1, int(max_pages))

        user_data = load_user_data(user_data_path) if user_data_path else load_user_data()
        self.answerer = ScreeningAnswerer(user_data, experience if experience not in (None, "") else 3)
        self.blocked_companies = [c.lower().strip() for c in user_data.get("Blocked companies", []) if c.strip()]

        self.playwright = self.browser = self.context = self.page = None
        self.applied_titles: list[str] = []
        self.stats = {"attempted": 0, "failed": 0, "result_pages": 0, "quota_reached": False}

    # ------------------------------------------------------------------ browser
    def init_browser(self):
        log("[INFO] Launching browser...")
        self.playwright = sync_playwright().start()
        # Naukri's CDN (Akamai) blocks headless Chromium; CI runs headed under xvfb.
        self.browser = self.playwright.chromium.launch(
            headless=self.headless, args=["--disable-blink-features=AutomationControlled"]
        )
        kwargs = {"user_agent": USER_AGENT, "viewport": {"width": 1366, "height": 768}, "locale": "en-IN"}
        if self.has_valid_storage_state():
            kwargs["storage_state"] = self.storage_state_path
            log(f"[INFO] Loaded saved session from {self.storage_state_path}")
        self.context = self.browser.new_context(**kwargs)
        self.page = self.context.new_page()
        self.page.set_default_timeout(30000)

    def close(self):
        for action in (
            self.save_storage_state,
            lambda: self.context and self.context.close(),
            lambda: self.browser and self.browser.close(),
            lambda: self.playwright and self.playwright.stop(),
        ):
            try:
                action()
            except Exception:
                pass

    def has_valid_storage_state(self) -> bool:
        if not self.storage_state_path or not Path(self.storage_state_path).is_file():
            return False
        try:
            data = json.loads(Path(self.storage_state_path).read_text(encoding="utf-8"))
            return isinstance(data.get("cookies"), list) and isinstance(data.get("origins"), list)
        except Exception as exc:
            log(f"[WARN] Ignoring invalid storage state {self.storage_state_path}: {exc}")
            return False

    def save_storage_state(self):
        if self.context and self.save_storage_state_path:
            Path(self.save_storage_state_path).parent.mkdir(parents=True, exist_ok=True)
            self.context.storage_state(path=str(self.save_storage_state_path))

    def _screenshot(self, name):
        try:
            DEBUG_DIR.mkdir(exist_ok=True)
            path = DEBUG_DIR / f"{name}_{int(time.time())}.png"
            self.page.screenshot(path=str(path))
            log(f"[DEBUG] Screenshot saved to {path}")
        except Exception:
            pass

    def _body_text(self, limit=600) -> str:
        try:
            return self.page.locator("body").inner_text(timeout=3000)[:limit]
        except Exception:
            return ""

    def _settle(self, network_timeout=8000):
        try:
            self.page.wait_for_load_state("domcontentloaded", timeout=15000)
        except Exception:
            pass
        try:
            self.page.wait_for_load_state("networkidle", timeout=network_timeout)
        except Exception:
            pass

    # -------------------------------------------------------------------- login
    def _visible(self, selector, ctx=None) -> bool:
        try:
            return (ctx or self.page).locator(selector).first.is_visible()
        except Exception:
            return False

    def _session_is_authenticated(self) -> bool:
        url = self.page.url.lower()
        if "login" in url or self._visible(LOGIN_FIELD_SELECTOR):
            return False
        if "access denied" in self._body_text(300).lower():
            return False
        return "/mnjuser/" in url

    def _restore_session(self) -> bool:
        if not self.has_valid_storage_state():
            return False
        try:
            self.page.goto(HOMEPAGE_URL, timeout=45000)
            self._settle(5000)
        except Exception as exc:
            log(f"[WARN] Could not open Naukri homepage: {exc}")
            return False
        if "access denied" in self._body_text(300).lower():
            log("[ERROR] Naukri returned 'Access Denied' (bot protection). Is the browser running headed?")
            return False
        if self._session_is_authenticated():
            log("[INFO] Reused saved browser session.")
            return True
        log("[WARN] Saved session is no longer valid; trying password login.")
        return False

    def login(self) -> bool:
        try:
            if self._restore_session():
                return True
            if not self.password:
                log("[ERROR] No valid session and no password provided.")
                return False

            log("[INFO] Starting password login...")
            self.page.goto(LOGIN_URL, timeout=45000)
            self._settle(5000)
            if "access denied" in self._body_text(300).lower():
                log("[ERROR] Naukri blocked the login page (Access Denied).")
                self._screenshot("login_access_denied")
                return False
            try:
                self.page.wait_for_selector(LOGIN_FIELD_SELECTOR, timeout=15000)
            except Exception:
                log("[ERROR] Login form not found.")
                self._screenshot("login_form_missing")
                return False

            self.page.locator(LOGIN_FIELD_SELECTOR).first.fill(self.email)
            self.page.locator(PASSWORD_FIELD_SELECTOR).first.fill(self.password)
            self.page.locator('button.blue-btn, button[type="submit"]').first.click()
            try:
                self.page.wait_for_url(re.compile(r"/mnjuser/"), timeout=20000)
            except Exception:
                pass

            if not self._session_is_authenticated() and self._otp_required():
                if not self.otp:
                    log(
                        "[ERROR] Login requires OTP. Refresh the JOBAUTO_STORAGE_STATE secret with "
                        "scripts/export_storage_state.py --upload-secret."
                    )
                    self._screenshot("login_failed")
                    return False
                self.page.locator(
                    'input[autocomplete="one-time-code"], input[placeholder*="OTP" i], input[type="tel"]'
                ).first.fill(self.otp)
                self.page.locator('button[type="submit"], button.blue-btn').first.click()
                try:
                    self.page.wait_for_url(re.compile(r"/mnjuser/"), timeout=20000)
                except Exception:
                    pass

            if self._session_is_authenticated():
                self.save_storage_state()
                log("[INFO] Login successful.")
                return True
            log(f"[ERROR] Login failed. Current URL: {self.page.url}")
            self._screenshot("login_failed")
            return False
        except Exception as exc:
            log(f"[ERROR] Login error: {exc}")
            self._screenshot("login_exception")
            return False

    def _otp_required(self) -> bool:
        if self._visible('input[autocomplete="one-time-code"], input[placeholder*="OTP" i]'):
            return True
        body = self._body_text(2000).lower()
        return any(token in body for token in ("enter otp", "one-time password", "verify otp", "verify mobile"))

    # ------------------------------------------------------------------- search
    def open_results_page(self, keyword, page_no=1) -> bool:
        url = build_search_url(keyword, self.experience, self.job_age, self.location, page_no)
        log(f"[INFO] Search '{keyword}' page {page_no}: {url}")
        self.page.goto(url, timeout=45000)
        self._settle()
        try:
            self.page.locator(JOB_CARD_SELECTOR).first.wait_for(state="visible", timeout=15000)
        except Exception:
            pass
        has_cards = self._has_job_cards()
        if has_cards:
            self.stats["result_pages"] += 1
        elif "access denied" in self._body_text(300).lower():
            log("[ERROR] Search page returned 'Access Denied'.")
            self._screenshot("search_access_denied")
        return has_cards

    def _has_job_cards(self) -> bool:
        try:
            return self.page.locator(JOB_CARD_SELECTOR).count() > 0
        except Exception:
            return False

    def collect_jobs(self) -> list[dict]:
        """Job cards on the current results page: href, title, company; company-site-only cards skipped."""
        jobs = self.page.evaluate(
            """(selector) => {
                const companySite = /apply on company|company site|company website/i;
                const seen = new Set();
                const out = [];
                for (const card of document.querySelectorAll(selector)) {
                    const text = (card.innerText || '').replace(/\\s+/g, ' ');
                    if (companySite.test(text)) continue;
                    const link = card.querySelector('a.title, a.jtitle, .title a, a[href*="job-listings"]');
                    const href = link && link.getAttribute('href');
                    if (!href || seen.has(href)) continue;
                    seen.add(href);
                    const company = card.querySelector('.comp-name, a.subTitle, [class*="comp-name"]');
                    out.push({
                        href,
                        title: (link.innerText || link.getAttribute('title') || '').trim(),
                        company: company ? (company.innerText || '').trim() : '',
                    });
                }
                return out;
            }""",
            JOB_CARD_SELECTOR,
        )
        return [dict(job, href=urljoin(NAUKRI + "/", job["href"])) for job in jobs]

    def is_company_blocked(self, company) -> bool:
        name = (company or "").lower()
        return bool(name) and any(blocked in name for blocked in self.blocked_companies)

    # -------------------------------------------------------------------- apply
    def _find_apply_button(self):
        """The Naukri-hosted Apply CTA; None when only 'Apply on company site' exists."""
        button = self.page.locator("#apply-button")
        for i in range(min(button.count(), 4)):
            candidate = button.nth(i)
            try:
                if candidate.is_visible() and re.search(r"\bapply\b", candidate.inner_text(timeout=2000), re.I):
                    return candidate
            except Exception:
                continue
        fallback = self.page.get_by_role("button", name=re.compile(r"^\s*(apply|apply now|i am interested)\s*$", re.I))
        for i in range(min(fallback.count(), 4)):
            candidate = fallback.nth(i)
            try:
                if candidate.is_visible():
                    return candidate
            except Exception:
                continue
        return None

    def _already_applied(self) -> bool:
        if self._visible("#already-applied"):
            return True
        return self._visible("button:has-text('Applied')") or self._visible("text=/already applied/i")

    def _apply_confirmed(self) -> bool:
        """Naukri's post-apply confirmation: saveApply page, 'Applied to "..."' banner, or Applied button."""
        for page in self.context.pages:
            if SUCCESS_URL_RE.search(page.url or ""):
                return True
        return (
            self._visible("text=/applied to\\s*[\"“']/i")
            or self._visible("text=/(application|applied) (submitted|successfully)/i")
            or self._already_applied()
        )

    def _check_quota(self):
        try:
            if self.page.get_by_text(QUOTA_TEXT_RE).first.is_visible():
                raise QuotaReached()
        except QuotaReached:
            raise
        except Exception:
            pass

    def _chatbot_visible(self) -> bool:
        return self._visible(".chatbot_MessageContainer")

    def _click_apply(self, button, reaction_ms=6000) -> bool:
        """Real (actionable) click; click again once if Naukri doesn't react.

        click(force=True) right after navigation was silently dropped before the
        React button hydrated — the cause of most old 'apply_failed' screenshots.
        """
        for attempt in (1, 2):
            try:
                button.scroll_into_view_if_needed(timeout=3000)
            except Exception:
                pass
            try:
                button.click(timeout=10000)
            except Exception as exc:
                log(f"[DEBUG] Normal click failed ({exc}); using force click.")
                button.click(force=True, timeout=5000)
            deadline = time.time() + reaction_ms / 1000
            while time.time() < deadline:
                if self._chatbot_visible() or self._apply_confirmed():
                    return True
                try:
                    if not button.is_visible():
                        return True
                except Exception:
                    return True
                self.page.wait_for_timeout(400)
            if attempt == 1:
                log("[DEBUG] No reaction to Apply click; clicking again.")
        return False

    def _answer_chatbot_step(self) -> str | None:
        """Answer the latest chatbot question. Returns the question text, or None if nothing to answer."""
        root = self.page.locator(".chatbot_MessageContainer").first
        try:
            question = self.page.locator(".botMsg").last.inner_text(timeout=2000).strip()
        except Exception:
            question = ""
        answer = self.answerer.answer(question)

        def pick(locator, label_of, clickable=lambda el: el):
            count = locator.count()
            if not count:
                return False
            labels = [label_of(locator.nth(i)) for i in range(count)]
            index = self.answerer.choose_option(answer, labels)
            target = clickable(locator.nth(max(index, 0)))
            try:
                target.click(timeout=5000)
            except Exception:
                target.dispatch_event("click")
            return True

        def label_el(input_el):
            # Naukri hides the real <input>; the visible, clickable element is its <label>.
            input_id = input_el.get_attribute("id") or ""
            if input_id:
                label = root.locator(f'label[for="{input_id}"]')
                if label.count():
                    return label.first
            return input_el

        def label_for(input_el):
            el = label_el(input_el)
            if el is input_el:
                return input_el.get_attribute("value") or ""
            return el.inner_text(timeout=1000)

        acted = False
        chips = root.locator(".chatbot_Chip")
        radios = root.locator('input[type="radio"]')
        checkboxes = root.locator('input[type="checkbox"]')
        suggestions = root.locator(".ssc__heading")
        text_box = root.locator(".textArea")
        if chips.count() and chips.first.is_visible():
            acted = pick(chips, lambda el: el.inner_text(timeout=1000))
        elif radios.count():
            acted = pick(radios, label_for, label_el)
        elif checkboxes.count():
            acted = pick(checkboxes, label_for, label_el)
        elif suggestions.count():
            acted = pick(suggestions, lambda el: el.inner_text(timeout=1000))
        elif text_box.count() and text_box.first.is_visible():
            text_box.first.fill(self.answerer.answer_text(question))
            acted = True
        if not acted:
            return None
        log(f"[CHAT] Q: {question[:120]!r} -> A: {answer[:60]!r}")

        send = self.page.locator(".sendMsg").first
        try:
            if send.is_visible() and send.is_enabled():
                send.click(timeout=5000)
        except Exception:
            pass
        self.page.wait_for_timeout(1200)
        return question

    def _wait_for_confirmation(self, timeout_ms=60000) -> bool:
        deadline = time.time() + timeout_ms / 1000
        last_question, repeats = None, 0
        while time.time() < deadline:
            if self._apply_confirmed():
                return True
            self._check_quota()
            if self._chatbot_visible():
                try:
                    question = self._answer_chatbot_step()
                except Exception as exc:
                    log(f"[DEBUG] Chatbot step error: {str(exc).splitlines()[0]}")
                    question = "<error>"
                if question is not None:
                    repeats = repeats + 1 if question == last_question else 0
                    last_question = question
                    if repeats >= 3:
                        log(f"[WARN] Chatbot keeps asking the same question: {question[:120]!r}")
                        break
                    continue
            self.page.wait_for_timeout(500)
        try:
            self.page.wait_for_load_state("load", timeout=5000)
        except Exception:
            pass
        return self._apply_confirmed()

    def apply_to_job(self, job) -> bool:
        """Open one job and apply. True only on a confirmed application."""
        self.page.goto(job["href"], timeout=45000)
        self._settle()
        self.page.wait_for_timeout(800)

        if self._already_applied():
            log(f"[SKIP] Already applied: {job['title'][:80]}")
            return False
        company = job.get("company") or ""
        try:
            company = company or self.page.locator('[class*="jd-header-comp-name"]').first.inner_text(timeout=2000)
        except Exception:
            pass
        if self.is_company_blocked(company):
            log(f"[SKIP] Blocked company '{company}': {job['title'][:80]}")
            return False

        button = self._find_apply_button()
        if button is None:
            reason = "company-site apply only" if self._visible("#company-site-button") else "no Apply button"
            log(f"[SKIP] {reason}: {job['title'][:80]}")
            return False

        self.stats["attempted"] += 1
        self._click_apply(button)
        if self._wait_for_confirmation():
            return True
        self._check_quota()
        self.stats["failed"] += 1
        log(f"[WARN] Apply not confirmed for '{job['title'][:80]}'. URL={self.page.url}")
        log(f"[WARN] Page excerpt: {self._body_text(400).replace(chr(10), ' ')}")
        self._screenshot("apply_failed")
        return False

    # ---------------------------------------------------------------------- run
    def run(self) -> dict:
        """Search + apply until the target is reached. Returns a status dict."""
        self.init_browser()
        try:
            if not self.login():
                return self._result("login_failed")
            seen = set()
            for query in self.search_queries:
                for page_no in range(1, self.max_pages + 1):
                    if len(self.applied_titles) >= self.target:
                        return self._result("ok")
                    if not self.open_results_page(query, page_no):
                        if page_no == 1:
                            log(f"[WARN] No results for '{query}'.")
                        break
                    jobs = [job for job in self.collect_jobs() if job["href"] not in seen]
                    seen.update(job["href"] for job in jobs)
                    eligible = []
                    for job in jobs:
                        if not is_target_job_title(job["title"]):
                            log(f"[SKIP] Title not targeted: {job['title'][:80]}")
                        elif self.is_company_blocked(job.get("company")):
                            log(f"[SKIP] Blocked company '{job['company']}': {job['title'][:80]}")
                        else:
                            eligible.append(job)
                    log(f"[INFO] {len(jobs)} new jobs, {len(eligible)} eligible on this page.")
                    for job in eligible:
                        if len(self.applied_titles) >= self.target:
                            return self._result("ok")
                        try:
                            if self.apply_to_job(job):
                                self.applied_titles.append(job["title"])
                                log(
                                    f"✅ Applied to {len(self.applied_titles)}/{self.target} jobs. "
                                    f"Title='{job['title'][:80]}'"
                                )
                        except QuotaReached:
                            log("[INFO] Naukri daily apply limit reached; stopping.")
                            self.stats["quota_reached"] = True
                            return self._result("quota_reached")
                        except Exception as exc:
                            self.stats["failed"] += 1
                            log(f"[WARN] Error on '{job['title'][:80]}': {exc}")
            return self._result("ok")
        finally:
            self.close()

    def _result(self, status) -> dict:
        result = {"status": status, "applied": len(self.applied_titles), "titles": list(self.applied_titles)}
        result.update(self.stats)
        log(
            f"[FINAL] status={status} applied={result['applied']} attempted={result['attempted']} "
            f"failed={result['failed']} result_pages={result['result_pages']}"
        )
        return result


def write_step_summary(result: dict, queries: list[str]) -> None:
    """Markdown summary for GitHub Actions (no-op locally)."""
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not path:
        return
    lines = [
        "## Job application summary",
        "",
        f"- Status: `{result.get('status')}`",
        f"- Searches: {', '.join(queries)}",
        f"- Applied: {result.get('applied', 0)} (attempted {result.get('attempted', 0)}, "
        f"failed {result.get('failed', 0)})",
    ]
    lines += [f"  - {title}" for title in result.get("titles", [])]
    with open(path, "a", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
