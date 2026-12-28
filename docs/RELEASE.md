# Release plan

Nothing in this file has been run. The owner runs it. Allow about two hours, at a quiet time.
**Do not merge the three pull requests before you read step 0.** Render may deploy `main` by itself.

## 0. Before anything

1. In Render, open the API service > Settings and turn **Auto-Deploy off**. (`render.yaml` also sets it to off, but the live setting decides until it is synced.)
2. **Suspend the API service now** and keep it suspended until step 6.
3. In Vercel, turn off automatic production deploys, or be ready to merge the website only at step 6. Vercel may also build a preview for the pull request. The new website does not start without its settings, so give the preview none.
4. Change these keys, as after any large security update: Supabase service-role key, Gemini key, Hugging Face token, reload token.
5. Check that the Hugging Face model repository is **private**. The model file holds the full history of rooms sold.

## 1. Backup

- Supabase > Database > Backups: make sure there is one from today. On a free plan run `pg_dump "$DATABASE_URL" -Fc -f before-release.dump` from your own computer.
- Try to restore it into an empty local database. A backup that was never restored is only a hope.

## 2. Compare the real tables with the migrations

The table definitions were not in the repositories. A first check of the live database (28 Dec 2026) found differences, and `0001` now repairs them:

| Found | What `0001` does |
|---|---|
| `events.id` and `events.description` are missing | Adds both. Every old event gets a number |
| No unique rule on `staffing_rules(department)` and `pricing_rules(room_type)` | Rows that are exactly the same become one, then the rule is added. Different values for one name: it **stops**, you choose |
| Several rows with different prices for one room type | Stops. Choose one for each with `scripts/choose_prices.sql` first. Prices can be changed later in the app |
| Columns that must be filled, but the app may leave them empty (`staff.email`, `daily_occupancy.adr` and others) | Lets them be empty. No value changes |
| No `feedback` table, but a `guest_feedback` | Makes `feedback` and copies every comment. `guest_feedback` stays as it is, as a backup. `0003` closes it for people |

An empty or unknown mood follows the rating (4-5 positive, 3 neutral, 1-2 negative), and an unknown source becomes "admin". `guest_feedback` keeps the original words.

1. Run `scripts/check_schema.sql` in the Supabase SQL editor. It only reads.
2. Read every row. `1 STOP` must be solved first. `2 repaired by 0001` needs nothing from you. The `3 ...` rows tell you what will change
   (`old rule` is written down and removed, `not known` is closed for people, `duplicates` keep the newest value,
   `department` names become the four fixed names) or are for looking at: `guest_feedback columns`, and old limits that may not fit the new names.
3. Restore the backup into a local copy, run the three migrations there, and start the API against it. Do this before touching the live database.

Guesses to check: see `docs/SCHEMA_GUESSES.md`.

## 3. Supabase Auth settings

- Authentication > Providers > Email: on. **Allow new users to sign up: off.** Minimum password length: 10.
- URL configuration: Site URL = your website.
- Email templates > Reset password: the link must be `{{ .SiteURL }}/reset-password?token={{ .TokenHash }}`.
- JWT settings: access token expiry 900 seconds. A copied login token keeps working until it expires, also after logging out.
  About emails: Supabase's own mail service is limited. Until you add your own SMTP there, the owner can make a reset link in **People and access**.

## 4. Migrations

Run in this order, each file in full: `0001_baseline.up.sql` (makes and repairs tables), `0002_accounts_and_columns.up.sql`, `0003_access_and_audit.up.sql`.
Each one is a single transaction: if it fails, nothing changes. If `0001` stops, it lists the reasons. Solve them and run it again. From `0001` on, the tables of this product are closed to everybody except the service key, so the old website and API may stop working then.
After 0003 nobody without an account can read any table, also tables this product does not know.
Run 0002 and 0003 directly after each other: until 0003 is done, nobody can use the new app.

## 5. First owner, settings and model

1. Set the variables from `.env.example` in your own shell and run
   `python scripts/create_owner.py --email you@... --name "Your Name"`. It prints a one-time link. It works once the website is live.
   The link expires (Supabase default: 1 hour for some projects, up to 24 hours). Make it just before step 6, or run the same command again for a new link.
   If the script says the email has an old login, use another email, or delete that old login in Supabase > Authentication first.
2. Set the variables in Render (see `.env.example`) and in Vercel (see the website README). In GitHub, for the training repository, see its README.
3. Merge the **training** pull request. Run the workflow by hand with "only test" first and read the report. Then run it with publishing.
   The last step (telling the API) fails while the API is suspended. That is expected; do step 6.4.
   If it refuses to publish, the model is not better than "same day last week". Then the app shows "no forecast yet" and everything else works.

## 6. Go live (minutes apart)

1. Merge the **website** pull request and deploy it. It sends login tokens. Until the API is up it shows "The server is waking up".
2. Merge the **API** pull request, resume the service and deploy it.
3. Open the owner link, choose a password, log in.
4. Settings > Model: activate the new version, or run the training workflow again.
5. Settings: confirm the **number of rooms** and the **hourly pay**. The old app overwrote saved settings with defaults, so old values are shown but not used until you confirm them.
6. Forecast and prices > Room types: check the base prices.
7. People and access: invite managers and staff. Link each staff account to a person in the staff list.

## 7. Checks

- `curl https://API/health` gives `{"status":"ok"}`.
- `curl -i https://API/backup`, `/staff`, `/forecast` give 401. `/docs` and `/openapi.json` give 404.
- `curl -i "https://PROJECT.supabase.co/rest/v1/staff?select=*" -H "apikey: ANON_KEY"` gives 401 or 403, not rows.
- Log in as owner, manager and staff. Staff see only **My shifts**, notifications and help.
- Change a price, open it in another browser, and find it in the audit log.
- Write one question to the assistant. The Gemini model name in the settings may be old: change `GEMINI_MODEL_CHAIN` if it fails.
- Old shifts are marked as drafts, because the old "publish" button never published anything. Review and publish them.
  **Do not press "Make a draft" for a week with old shifts you want to keep:** it replaces them. (The old ones stay readable in the audit log.)
- People who used the old website may see "Old unsent data". Those prices and shifts never reached the server.

## 8. Going back

- **Website or API broken, data fine:** redeploy the previous website, but **never** the previous API. Suspend the API instead and fix forward.
- **Migration problem:** run `0003 ... down.sql`, then `0002 ... down.sql`, then `0001 ... down.sql`. The last one removes only what `0001` added; `guest_feedback` still has the comments from before. New accounts, model versions and forecast history are deleted. Tables stay closed to anonymous users. If in doubt, restore the backup.
- **Bad forecast:** Settings > Model > Go back to the earlier version. No deploy is needed.
