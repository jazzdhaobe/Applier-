"""CLI: python -m jab --email you@example.com --apply"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

from .modules.naukri import NaukriBot, write_step_summary

# Keyword pool. Each run picks a random plan from it (see plan_search_queries).
SEARCH_POOL = (
    "Senior AI Engineer",
    "AI Engineer",
    "Generative AI Engineer",
    "Senior Software Engineer",
    "Software Engineer",
    "AI Full Stack Developer",
    "Senior Full Stack Developer",
    "Full Stack Developer",
    "Senior Backend Engineer",
    "Backend Engineer",
    "Senior Frontend Engineer",
    "Frontend Developer",
)
DEFAULT_STORAGE_STATE = ".auth/storage_state.json"


def get_env(name, default=None):
    value = os.getenv(name)
    if value is None:
        return default
    value = value.strip()
    return value if value else default


def parse_int(value, default):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def plan_search_queries(rng: random.Random, pool=SEARCH_POOL) -> tuple[str, list[str]]:
    """Vary searches between runs.

    - focused: 1-2 keywords (e.g. just "AI Engineer")
    - ai:      every AI keyword, shuffled
    - mixed:   3-6 random keywords
    - all:     the whole pool, shuffled
    """
    mode = rng.choice(("focused", "ai", "mixed", "all"))
    if mode == "focused":
        queries = rng.sample(list(pool), rng.randint(1, 2))
    elif mode == "ai":
        ai = [k for k in pool if "AI" in k] or list(pool)
        queries = rng.sample(ai, len(ai))
    elif mode == "mixed":
        queries = rng.sample(list(pool), min(len(pool), rng.randint(3, 6)))
    else:
        queries = rng.sample(list(pool), len(pool))
    return mode, queries


def resolve_search(args, rng: random.Random) -> tuple[str, list[str]]:
    explicit = args.search or get_env("JOBAUTO_SEARCH")
    if explicit:
        return "explicit", [q.strip() for q in explicit.split(",") if q.strip()]
    return plan_search_queries(rng)


def resolve_config(args):
    password = args.password or get_env("JOBAUTO_PASSWORD")
    storage_state_path = args.storage_state or get_env("JOBAUTO_STORAGE_STATE_PATH")
    storage_state_json = get_env("JOBAUTO_STORAGE_STATE")

    if args.fresh_login:
        storage_state_path = None
    elif storage_state_path is None and storage_state_json:
        storage_state_path = DEFAULT_STORAGE_STATE
        Path(storage_state_path).parent.mkdir(parents=True, exist_ok=True)
        Path(storage_state_path).write_text(storage_state_json, encoding="utf-8")
    elif storage_state_path is None and Path(DEFAULT_STORAGE_STATE).exists():
        storage_state_path = DEFAULT_STORAGE_STATE

    if not password and storage_state_path is None:
        raise SystemExit(
            "Missing password or saved session. Pass --password / JOBAUTO_PASSWORD, or provide "
            "--storage-state / JOBAUTO_STORAGE_STATE_PATH / JOBAUTO_STORAGE_STATE."
        )

    seed = get_env("JOBAUTO_SEED")
    rng = random.Random(seed) if seed is not None else random.Random()
    mode, queries = resolve_search(args, rng)

    return {
        "email": args.email,
        "password": password,
        "number": parse_int(args.number, parse_int(get_env("JOBAUTO_NUMBER"), 30)),
        "search_mode": mode,
        "search_queries": queries,
        "experience": parse_int(args.experience, parse_int(get_env("JOBAUTO_EXPERIENCE"), 3)),
        "location": args.location or get_env("JOBAUTO_LOCATION") or "",
        "job_age": parse_int(args.job_age, parse_int(get_env("JOBAUTO_JOBAGE"), 7)),
        "max_pages": parse_int(args.max_pages, parse_int(get_env("JOBAUTO_MAX_PAGES"), 3)),
        "headless": args.headless,
        "otp": args.otp or get_env("JOBAUTO_OTP"),
        "storage_state_path": storage_state_path,
        "save_storage_state_path": args.save_storage_state or storage_state_path,
    }


def exit_code_for(result: dict) -> int:
    """0 = healthy run, 1 = something is broken and needs attention.

    Broken: login failed; no search returned a results page; or jobs were
    attempted but none could be confirmed. A run that simply found nothing new
    to apply to (or hit Naukri's daily limit) is healthy.
    """
    status = result.get("status")
    if status == "login_failed":
        return 1
    if status == "quota_reached" or result.get("applied", 0) > 0:
        return 0
    if result.get("result_pages", 0) == 0:
        print("[ERROR] No search returned a results page; Naukri markup or access changed.", file=sys.stderr)
        return 1
    if result.get("attempted", 0) > 0:
        print("[ERROR] Every attempted application failed to confirm.", file=sys.stderr)
        return 1
    print("[INFO] No new eligible jobs this run.")
    return 0


def build_parser():
    parser = argparse.ArgumentParser(description="Auto-apply to Naukri jobs")
    parser.add_argument("--email", required=True, help="Naukri account email")
    parser.add_argument("--apply", action="store_true", help="search and apply")
    parser.add_argument("--verify-login", action="store_true", help="only check the login/session, then exit")
    parser.add_argument("--dry-run", action="store_true", help="print resolved settings and exit")
    parser.add_argument("--filters", action="store_true", help=argparse.SUPPRESS)  # legacy no-op
    parser.add_argument("--password", help="Naukri password (or JOBAUTO_PASSWORD)")
    parser.add_argument("--search", help="comma-separated keywords (default: random plan from the pool)")
    parser.add_argument("--experience", help="years of experience filter (default 3)")
    parser.add_argument("--location", help="location filter")
    parser.add_argument("--job-age", help="max job age in days (default 7)")
    parser.add_argument("--number", help="max applications this run (default 30)")
    parser.add_argument("--max-pages", help="result pages per keyword (default 3)")
    parser.add_argument("--headless", action="store_true", help="headless browser (Naukri usually blocks this)")
    parser.add_argument("--otp", help="OTP if Naukri asks for one")
    parser.add_argument("--storage-state", help="Playwright storage state to reuse")
    parser.add_argument("--save-storage-state", help="where to save the session after login")
    parser.add_argument("--fresh-login", action="store_true", help="ignore any saved session")
    return parser


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    args = build_parser().parse_args(argv)
    config = resolve_config(args)

    if args.dry_run:
        print(json.dumps({k: v for k, v in config.items() if k != "password"}, indent=2, sort_keys=True))
        return 0
    if not (args.apply or args.verify_login):
        print("Use --apply to start applying (or --verify-login / --dry-run).")
        return 0

    bot = NaukriBot(
        config["email"],
        config["password"],
        config["number"],
        headless=config["headless"],
        otp=config["otp"],
        storage_state_path=config["storage_state_path"],
        save_storage_state_path=config["save_storage_state_path"],
        search_queries=config["search_queries"],
        experience=config["experience"],
        location=config["location"],
        job_age=config["job_age"],
        max_pages=config["max_pages"],
    )

    if args.verify_login:
        bot.init_browser()
        try:
            ok = bot.login()
        finally:
            bot.close()
        print("Login verification succeeded." if ok else "Login verification failed.")
        return 0 if ok else 1

    print(f"[INFO] Search plan ({config['search_mode']}): {', '.join(config['search_queries'])}", flush=True)
    result = bot.run()
    write_step_summary(result, config["search_queries"])
    return exit_code_for(result)


if __name__ == "__main__":
    sys.exit(main())
