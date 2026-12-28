#!/usr/bin/env bash
# Local database + auth. Usage: dev/stack.sh up | reset | down
# A second copy for tests: STACK_NAME=gezana-test DB_PORT=55322 API_PORT=55321 dev/stack.sh reset
set -euo pipefail
cd "$(dirname "$0")"
DB=postgres://postgres:postgres@localhost:${DB_PORT:-54322}/postgres
case "${1:-up}" in
  down) docker compose down -v ;;
  up|reset)
    [ "${1:-up}" = reset ] && docker compose down -v
    docker compose up -d --quiet-pull
    for _ in $(seq 60); do curl -sf localhost:${API_PORT:-54321}/auth/v1/health >/dev/null && break; sleep 1; done
    for f in ../migrations/*.up.sql; do psql -q -v ON_ERROR_STOP=1 "$DB" -f "$f"; done
    for _ in $(seq 30); do curl -s localhost:${API_PORT:-54321}/rest/v1/ | grep -q app_users && break; sleep 1; done
    echo "ready on port ${API_PORT:-54321}" ;;
esac
