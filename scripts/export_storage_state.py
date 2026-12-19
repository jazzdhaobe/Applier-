"""Log in to Naukri locally and save the session for GitHub Actions.

  python scripts/export_storage_state.py --email you@example.com --password ... [--otp 123456] [--upload-secret]

Writes a compact .auth/storage_state.json (Naukri cookies only). With
--upload-secret it is stored as the JOBAUTO_STORAGE_STATE Actions secret via
the GitHub CLI (`gh`), for the repository given by --repo.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO_ROOT / ".auth" / "storage_state.json"
DEFAULT_REPO = "jazzdhaobe/Applier-"
SECRET_NAME = "JOBAUTO_STORAGE_STATE"


def compact_storage_state(path: Path) -> int:
    data = json.loads(path.read_text(encoding="utf-8"))
    cookies = [c for c in data.get("cookies", []) if c.get("domain", "").lstrip(".").endswith("naukri.com")]
    path.write_text(json.dumps({"cookies": cookies, "origins": []}, separators=(",", ":")), encoding="utf-8")
    return len(cookies)


def upload_secret(path: Path, repo: str) -> None:
    with path.open("rb") as handle:
        subprocess.run(["gh", "secret", "set", SECRET_NAME, "--repo", repo], stdin=handle, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Export the Naukri session for CI")
    parser.add_argument("--email", required=True)
    parser.add_argument("--password", required=True)
    parser.add_argument("--otp", help="OTP if Naukri asks for one")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--upload-secret", action="store_true", help=f"store the session as the {SECRET_NAME} secret")
    parser.add_argument("--repo", default=DEFAULT_REPO)
    args = parser.parse_args()

    sys.path.insert(0, str(REPO_ROOT))
    from jab.modules.naukri import NaukriBot

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    bot = NaukriBot(
        args.email,
        args.password,
        1,
        otp=args.otp,
        storage_state_path=str(output) if output.exists() else None,
        save_storage_state_path=str(output),
    )
    bot.init_browser()
    try:
        if not bot.login():
            print("[ERROR] Login failed; session not exported.", file=sys.stderr)
            return 1
        bot.save_storage_state()
    finally:
        bot.close()

    cookies = compact_storage_state(output)
    print(f"[OK] Wrote {output} ({output.stat().st_size} bytes, {cookies} Naukri cookies)")
    if args.upload_secret:
        upload_secret(output, args.repo)
        print(f"[OK] Updated {SECRET_NAME} on {args.repo}")
    else:
        print(f"Run again with --upload-secret (or `gh secret set {SECRET_NAME} --repo {args.repo} < {output}`).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
