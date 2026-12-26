#!/usr/bin/env bash
# Local database + auth. Usage: dev/stack.sh up | reset | down
set -euo pipefail
cd "$(dirname "$0")"
DB=postgres://postgres:postgres@localhost:54322/postgres
case "${1:-up}" in
  down) docker compose down -v ;;
  up|reset)
    [ "${1:-up}" = reset ] && docker compose down -v
    docker compose up -d --quiet-pull
    for _ in $(seq 60); do curl -sf localhost:54321/auth/v1/health >/dev/null && break; sleep 1; done
    for f in ../migrations/*.up.sql; do psql -q -v ON_ERROR_STOP=1 "$DB" -f "$f"; done
    for _ in $(seq 30); do curl -s localhost:54321/rest/v1/ | grep -q app_users && break; sleep 1; done
    echo "ready: http://localhost:54321" ;;
esac
