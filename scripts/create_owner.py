"""Creates the first owner account. Run it once, from a safe computer, with the same settings as the server.

    python scripts/create_owner.py --email you@your-hotel.com --name "Your Name"

It prints a link that works once. Open it and choose your own password. There is no default password.
If the link is too old, run it again with the same email. It refuses to make a second owner: the owner invites people inside the app.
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
        owner = db.first("app_users", "email", [("role", "eq.owner"), ("is_active", "eq.true"), ("email", f"eq.{email}")])
        if not owner and db.first("app_users", "user_id", [("role", "eq.owner"), ("is_active", "eq.true")]):
            print("There is already an active owner. Ask them to invite you.")
            return 1
        # The same owner may ask for a new link, for example when the first one is too old.
        kind, page = ("recovery", "reset-password") if owner else ("invite", "accept-invite")
        headers = {"apikey": cfg.service_key, "Authorization": f"Bearer {cfg.service_key}"}
        res = http.post(f"{cfg.supabase_url}/auth/v1/admin/generate_link", json={"type": kind, "email": email}, headers=headers)
        if res.status_code == 422:
            print("This email has an old login. Delete it in Supabase under Authentication, Users. Then run this again.")
            return 1
        if res.status_code != 200:
            print(f"The login service refused this ({res.status_code}). Nothing was created.")
            return 1
        made = res.json()
        if not owner:
            db.insert("app_users", {"user_id": made["id"], "email": email, "full_name": given.name, "role": "owner"})
    print("Open this link once to choose a password. Do not share it:\n")
    print(f"{cfg.site_url}/{page}?token={made['hashed_token']}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ConfigError, Problem) as exc:
        sys.exit(str(exc))
