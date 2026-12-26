# Gezana Solution API

FastAPI service for the resort desk: forecast, prices, staff, schedule, promotions, feedback, revenue, accounts and the assistant.
It works with the website (`kuriftu-resort`) and the training job (`resort-forecast-system`).

- [What each endpoint does and who may use it](docs/CONTRACT.md)
- [How to release](docs/RELEASE.md) (read this before you merge or deploy)
- [Guesses about the live database](docs/SCHEMA_GUESSES.md)

## How it stays safe

- Every request needs a Supabase login. The role (`owner`, `manager`, `staff`) is read from the database each time, so a change works at once.
- A route without a role stops the server from starting. Missing settings also stop it.
- Requests use the person's own login, so the database rules (row-level security) apply too. The service key is used only where a comment says why.
- The database writes the audit log itself, in the same transaction as the change.
- The forecast model is JSON, from an exact commit, with a checksum. A bad model is refused and the last good one stays.

## Run it on your computer

You need Docker, `psql`, Python 3.11 and the packages in `requirements-dev.txt`.

```bash
dev/stack.sh up                      # database and login server, invented keys
python dev/seed.py                   # invented data and four logins
eval "$(python dev/seed.py --env)"   # settings for this shell
uvicorn main:app --port 8000
```

## Tests

They use a second copy of the stack, so your demo data stays.

```bash
STACK_NAME=gezana-test DB_PORT=55322 API_PORT=55321 dev/stack.sh reset
API_PORT=55321 LOCAL_MODELS=/tmp/gezana-test-models python dev/seed.py
pytest -q && ruff check . && mypy
```

## Files

| File | What |
|---|---|
| `gezana_api/auth.py` | login check and roles |
| `gezana_api/db.py` | small client for the database API |
| `gezana_api/planning.py` | rules for staffing need, prices and shifts (no database) |
| `gezana_api/model_store.py` | loads, checks and rolls back the forecast model |
| `gezana_api/routes_*.py` | endpoints |
| `gezana_api/chat.py` | assistant |
| `migrations/` | database changes, each with a step back |
