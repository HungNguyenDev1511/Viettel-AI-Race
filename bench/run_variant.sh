#!/usr/bin/env bash
# Chạy end-to-end 1 biến thể compose: up -> chờ healthcheck -> replay_trace.py -> down.
# Chỉ chạy được trên máy có GPU NVIDIA thật (vd. thuê H200 MIG) — máy dev macOS không có
# nvidia runtime nên bước "up" sẽ fail tại đây, đó là kỳ vọng.
#
# Usage:
#   ./run_variant.sh ../docker-compose.v2.yml --tokenizer /model --repeats 3 --out step1.json
#   ./run_variant.sh ../variants/docker-compose.e3_chunk_992.yml --tokenizer /model --out e3_992.json
set -euo pipefail

COMPOSE_FILE="${1:?Usage: run_variant.sh <compose-file> [replay_trace.py args...]}"
shift || true

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_URL="${BASE_URL:-http://localhost:8000}"
HEALTH_TIMEOUT_S="${HEALTH_TIMEOUT_S:-300}"

echo "[run_variant] up: $COMPOSE_FILE"
docker compose -f "$COMPOSE_FILE" up -d

cleanup() {
  echo "[run_variant] down: $COMPOSE_FILE"
  docker compose -f "$COMPOSE_FILE" down
}
trap cleanup EXIT

echo "[run_variant] waiting healthcheck (timeout ${HEALTH_TIMEOUT_S}s)..."
elapsed=0
until curl -sf "${BASE_URL}/health" > /dev/null 2>&1; do
  sleep 3
  elapsed=$((elapsed + 3))
  if [ "$elapsed" -ge "$HEALTH_TIMEOUT_S" ]; then
    echo "[run_variant] FAILED: server not healthy after ${HEALTH_TIMEOUT_S}s"
    docker compose -f "$COMPOSE_FILE" logs --tail 100
    exit 1
  fi
done
echo "[run_variant] healthy after ${elapsed}s (cold-start — ghi lại số này, đối chiếu healthcheck timeout của BTC)"

python3 "$SCRIPT_DIR/replay_trace.py" --base-url "$BASE_URL" "$@"
