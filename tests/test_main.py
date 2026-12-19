import random
import unittest
from unittest.mock import patch

import jab.__main__ as main_module


class SearchPlanTest(unittest.TestCase):
    def test_plans_vary_and_stay_within_pool(self):
        modes, sizes = set(), set()
        for seed in range(200):
            mode, queries = main_module.plan_search_queries(random.Random(seed))
            modes.add(mode)
            sizes.add(len(queries))
            self.assertTrue(queries)
            self.assertEqual(len(queries), len(set(queries)))
            self.assertTrue(set(queries) <= set(main_module.SEARCH_POOL))
            if mode == "ai":
                self.assertTrue(all("AI" in q for q in queries))
        self.assertEqual(modes, {"focused", "ai", "mixed", "all"})
        self.assertIn(1, sizes)
        self.assertIn(len(main_module.SEARCH_POOL), sizes)

    def test_explicit_search_overrides_plan(self):
        args = main_module.build_parser().parse_args(
            ["--email", "u@example.com", "--password", "x", "--fresh-login", "--search", "AI Engineer, Backend Engineer"]
        )
        with patch.object(main_module, "get_env", side_effect=lambda name, default=None: default):
            config = main_module.resolve_config(args)
        self.assertEqual(config["search_mode"], "explicit")
        self.assertEqual(config["search_queries"], ["AI Engineer", "Backend Engineer"])
        self.assertEqual(config["experience"], 3)
        self.assertEqual(config["job_age"], 7)


class ExitCodeTest(unittest.TestCase):
    def base(self, **kw):
        result = {"status": "ok", "applied": 0, "attempted": 0, "failed": 0, "result_pages": 2}
        result.update(kw)
        return result

    def test_success_when_applied(self):
        self.assertEqual(main_module.exit_code_for(self.base(applied=3, attempted=4, failed=1)), 0)

    def test_success_when_nothing_new(self):
        self.assertEqual(main_module.exit_code_for(self.base()), 0)

    def test_success_when_quota_reached(self):
        self.assertEqual(main_module.exit_code_for(self.base(status="quota_reached")), 0)

    def test_failure_on_login(self):
        self.assertEqual(main_module.exit_code_for(self.base(status="login_failed")), 1)

    def test_failure_when_search_broken(self):
        self.assertEqual(main_module.exit_code_for(self.base(result_pages=0)), 1)

    def test_failure_when_every_apply_unconfirmed(self):
        self.assertEqual(main_module.exit_code_for(self.base(attempted=4, failed=4)), 1)


class VerifyLoginTest(unittest.TestCase):
    def test_verify_login(self):
        calls = []

        class DummyBot:
            def __init__(self, *a, **k):
                pass

            def init_browser(self):
                calls.append("init")

            def login(self):
                calls.append("login")
                return True

            def close(self):
                calls.append("close")

        with patch.object(main_module, "NaukriBot", DummyBot), patch.object(
            main_module, "get_env", side_effect=lambda name, default=None: default
        ):
            code = main_module.main(["--email", "u@example.com", "--password", "x", "--fresh-login", "--verify-login"])
        self.assertEqual(code, 0)
        self.assertEqual(calls, ["init", "login", "close"])


if __name__ == "__main__":
    unittest.main()
