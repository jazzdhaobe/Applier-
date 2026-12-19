import unittest
from unittest.mock import MagicMock, patch

from jab.modules.naukri import NaukriBot, QuotaReached, build_search_url, is_target_job_title


def make_bot(**kwargs):
    defaults = dict(search_queries=["Senior AI Engineer"], experience=3, job_age=7)
    defaults.update(kwargs)
    with patch("jab.modules.naukri.load_user_data", return_value={"Blocked companies": ["Accenture"]}):
        bot = NaukriBot("user@example.com", "pw", 5, **defaults)
    bot.page = MagicMock()
    bot.context = MagicMock()
    bot.context.pages = [bot.page]
    return bot


class SearchUrlTest(unittest.TestCase):
    def test_canonical_results_url(self):
        self.assertEqual(
            build_search_url("Senior AI Engineer", 3, 7),
            "https://www.naukri.com/senior-ai-engineer-jobs?k=senior%20ai%20engineer&experience=3&jobAge=7",
        )

    def test_location_punctuation_and_pagination(self):
        self.assertEqual(
            build_search_url("AI/ML Engineer", 3, 7, "Pune", page=2),
            "https://www.naukri.com/ai-ml-engineer-jobs-in-pune-2?k=ai%2Fml%20engineer&l=pune&experience=3&jobAge=7",
        )

    def test_empty_keyword_rejected(self):
        with self.assertRaises(ValueError):
            build_search_url("  ", 3, 7)


class RunLoopTest(unittest.TestCase):
    def _bot(self, pages, outcomes, **kwargs):
        """pages: {(query, page_no): [jobs]} ; outcomes: {href: bool}."""
        bot = make_bot(**kwargs)
        bot.init_browser = MagicMock()
        bot.close = MagicMock()
        bot.login = MagicMock(return_value=True)
        state = {}

        def open_results(query, page_no):
            state["jobs"] = pages.get((query, page_no))
            if state["jobs"] is None:
                return False
            bot.stats["result_pages"] += 1
            return True

        def apply_to_job(job):
            bot.stats["attempted"] += 1
            result = outcomes.get(job["href"], True)
            if isinstance(result, Exception):
                raise result
            if not result:
                bot.stats["failed"] += 1
            return result

        bot.open_results_page = MagicMock(side_effect=open_results)
        bot.collect_jobs = MagicMock(side_effect=lambda: state["jobs"])
        bot.apply_to_job = MagicMock(side_effect=apply_to_job)
        return bot

    @staticmethod
    def job(n, title="AI Engineer", company="Acme"):
        return {"href": f"https://www.naukri.com/job-listings-{n}", "title": title, "company": company}

    def test_applies_across_pages_and_queries_until_target(self):
        pages = {
            ("Senior AI Engineer", 1): [self.job(1), self.job(2)],
            ("Senior AI Engineer", 2): [self.job(3)],
            ("Backend Engineer", 1): [self.job(4, "Backend Engineer"), self.job(5, "Backend Engineer")],
        }
        bot = self._bot(pages, {}, search_queries=["Senior AI Engineer", "Backend Engineer"])
        result = bot.run()
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["applied"], 5)
        self.assertEqual(result["failed"], 0)
        bot.close.assert_called_once()

    def test_stops_at_target(self):
        pages = {("Senior AI Engineer", 1): [self.job(i) for i in range(10)]}
        result = self._bot(pages, {}).run()
        self.assertEqual(result["applied"], 5)
        self.assertEqual(result["failed"], 0)

    def test_log_survives_non_utf8_stdout(self):
        import io, sys
        from jab.modules.naukri import log
        raw = io.BytesIO()
        stream = io.TextIOWrapper(raw, encoding="cp1252", errors="strict")
        with patch.object(sys, "stdout", stream):
            log("✅ Applied to 1/5 jobs. Title='AI Engineer'")
        stream.flush()
        self.assertIn(b"Applied to 1/5", raw.getvalue())

    def test_skips_duplicates_untargeted_titles_and_blocked_companies(self):
        pages = {
            ("Senior AI Engineer", 1): [
                self.job(1),
                self.job(2, title="Java Full Stack Developer"),
                self.job(3, company="Accenture Solutions"),
            ],
            ("Senior AI Engineer", 2): [self.job(1)],
        }
        bot = self._bot(pages, {})
        result = bot.run()
        self.assertEqual(result["applied"], 1)
        self.assertEqual(bot.apply_to_job.call_count, 1)

    def test_quota_stops_run(self):
        pages = {("Senior AI Engineer", 1): [self.job(1), self.job(2), self.job(3)]}
        bot = self._bot(pages, {"https://www.naukri.com/job-listings-2": QuotaReached()})
        result = bot.run()
        self.assertEqual(result["status"], "quota_reached")
        self.assertEqual(result["applied"], 1)

    def test_login_failure(self):
        bot = self._bot({}, {})
        bot.login.return_value = False
        self.assertEqual(bot.run()["status"], "login_failed")
        bot.close.assert_called_once()

    def test_error_on_one_job_does_not_stop_run(self):
        pages = {("Senior AI Engineer", 1): [self.job(1), self.job(2)]}
        bot = self._bot(pages, {"https://www.naukri.com/job-listings-1": RuntimeError("boom")})
        self.assertEqual(bot.run()["applied"], 1)


class ApplyDetectionTest(unittest.TestCase):
    def _bot_with_visible(self, visible_selectors=(), url="https://www.naukri.com/job-listings-x"):
        bot = make_bot()
        bot.page.url = url

        def locator(selector):
            loc = MagicMock()
            loc.first.is_visible.return_value = any(selector.startswith(s) for s in visible_selectors)
            return loc

        bot.page.locator.side_effect = locator
        return bot

    def test_save_apply_page_is_success(self):
        bot = self._bot_with_visible(url="https://www.naukri.com/myapply/saveApply?strJobsarr=%5B1%5D")
        self.assertTrue(bot._apply_confirmed())

    def test_applied_to_banner_is_success(self):
        self.assertTrue(self._bot_with_visible(["text=/applied to"])._apply_confirmed())

    def test_plain_job_page_is_not_success(self):
        self.assertFalse(self._bot_with_visible()._apply_confirmed())

    def test_confirmation_detected_after_deadline(self):
        bot = make_bot()
        bot._apply_confirmed = MagicMock(side_effect=[True])
        self.assertTrue(bot._wait_for_confirmation(timeout_ms=0))

    def test_unconfirmed_apply_returns_false(self):
        bot = make_bot()
        bot._apply_confirmed = MagicMock(return_value=False)
        bot._chatbot_visible = MagicMock(return_value=False)
        bot._check_quota = MagicMock()
        self.assertFalse(bot._wait_for_confirmation(timeout_ms=600))

    def test_repeated_chatbot_question_gives_up(self):
        bot = make_bot()
        bot._apply_confirmed = MagicMock(return_value=False)
        bot._chatbot_visible = MagicMock(return_value=True)
        bot._check_quota = MagicMock()
        bot._answer_chatbot_step = MagicMock(return_value="Same question?")
        self.assertFalse(bot._wait_for_confirmation(timeout_ms=60000))
        self.assertEqual(bot._answer_chatbot_step.call_count, 4)

    def test_apply_click_retries_without_force(self):
        bot = make_bot()
        bot._chatbot_visible = MagicMock(return_value=False)
        bot._apply_confirmed = MagicMock(return_value=False)
        button = MagicMock()
        button.is_visible.return_value = True
        self.assertFalse(bot._click_apply(button, reaction_ms=0))
        self.assertEqual(button.click.call_count, 2)
        for call in button.click.call_args_list:
            self.assertNotIn("force", call.kwargs)

    def test_apply_click_stops_once_chatbot_opens(self):
        bot = make_bot()
        bot._chatbot_visible = MagicMock(return_value=True)
        button = MagicMock()
        self.assertTrue(bot._click_apply(button))
        self.assertEqual(button.click.call_count, 1)

    def test_apply_to_job_skips_company_site_only(self):
        bot = make_bot()
        bot._settle = MagicMock()
        bot._already_applied = MagicMock(return_value=False)
        bot._find_apply_button = MagicMock(return_value=None)
        bot._click_apply = MagicMock()
        self.assertFalse(bot.apply_to_job({"href": "https://x", "title": "AI Engineer", "company": "Acme"}))
        bot._click_apply.assert_not_called()
        self.assertEqual(bot.stats["attempted"], 0)


class TargetJobTitleTest(unittest.TestCase):
    def test_accepts_target_roles(self):
        for title in (
            "Senior AI Engineer",
            "Mid-Level Software Engineer",
            "Senior Backend Engineer",
            "Frontend Developer",
            "Generative AI Developer",
            "AI Full-Stack Engineer",
            "LangGraph Agent Engineer",
            "GraphRAG Developer",
        ):
            with self.subTest(title=title):
                self.assertTrue(is_target_job_title(title))

    def test_rejects_other_roles(self):
        for title in (
            "Python Software Developer",
            "Kubernetes Platform Engineer",
            "Electrical Transformers Engineer",
            ".NET Developer",
            "Java Full Stack Developer",
            "Consultant - Partnerships & Strategy (Contractual)",
            "",
        ):
            with self.subTest(title=title):
                self.assertFalse(is_target_job_title(title))


if __name__ == "__main__":
    unittest.main()
