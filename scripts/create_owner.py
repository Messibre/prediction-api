"""Creates the first owner account. Run it once, from a safe computer, with the same settings as the server.

    python scripts/create_owner.py --email you@your-hotel.com --name "Your Name"

It prints a link that works once. Open it and choose your own password. There is no default password.
It refuses if an active owner already exists: after that, the owner invites people inside the app.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx

from gezana_api.config import ConfigError, load_config
from gezana_api.db import Db
from gezana_api.errors import Problem


def main() -> int:
    args = argparse.ArgumentParser()
    args.add_argument("--email", required=True)
    args.add_argument("--name", required=True)
    given = args.parse_args()
    email = given.email.strip().lower()
    cfg = load_config()
    with httpx.Client(timeout=20) as http:
        db = Db(http, cfg.supabase_url, cfg.service_key, cfg.service_key)
        if db.first("app_users", "user_id", [("role", "eq.owner"), ("is_active", "eq.true")]):
            print("There is already an active owner. Ask them to invite you.")
            return 1
        headers = {"apikey": cfg.service_key, "Authorization": f"Bearer {cfg.service_key}"}
        # If this email already has a login, an invite is refused, so a reset link is made instead.
        page = ""
        for kind, page in (("invite", "accept-invite"), ("recovery", "reset-password")):  # noqa: B007
            res = http.post(f"{cfg.supabase_url}/auth/v1/admin/generate_link", json={"type": kind, "email": email}, headers=headers)
            if res.status_code == 200:
                break
        else:
            print(f"The login service refused this ({res.status_code}). Nothing was created.")
            return 1
        made = res.json()
        db.upsert("app_users", {"user_id": made["id"], "email": email, "full_name": given.name, "role": "owner", "is_active": True}, "user_id")
    print("Owner created. Open this link once to choose a password. Do not share it:\n")
    print(f"{cfg.site_url}/{page}?token={made['hashed_token']}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ConfigError, Problem) as exc:
        sys.exit(str(exc))
