#!/usr/bin/env bash
# Starts the EvidenceFlow AI local demo in one command on macOS / Linux.
# 1. Creates .env from .env.example if missing (and replaces placeholder API_KEY).
# 2. Starts Docker Compose backend services and waits for healthy /health.
# 3. Runs the one-shot prewarm container to warm example queries.
# 4. Starts the local Streamlit demo UI pointing at http://127.0.0.1:8000.

set -euo pipefail

SKIP_STREAMLIT=0
API_URL="http://127.0.0.1:8000"

for arg in "$@"; do
  case "$arg" in
    --skip-streamlit) SKIP_STREAMLIT=1 ;;
    *)
      echo "Unknown option: $arg" >&2
      echo "Usage: $0 [--skip-streamlit]" >&2
      exit 1
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

# 1. Ensure .env exists
if [ ! -f .env ]; then
  echo "[1/4] Creating .env from .env.example..."
  cp .env.example .env
  if grep -q '^API_KEY=your_api_key_here$' .env; then
    GEN_KEY="$(python3 -c 'import secrets; print(secrets.token_hex(24))')"
    sed -i.bak "s/^API_KEY=your_api_key_here$/API_KEY=${GEN_KEY}/" .env && rm -f .env.bak
  fi
  if grep -q '^GEMINI_API_KEY=your_gemini_api_key_here$' .env; then
    echo "      No GEMINI_API_KEY configured yet; clearing placeholder so offline fallback works cleanly."
    sed -i.bak "s/^GEMINI_API_KEY=your_gemini_api_key_here$/GEMINI_API_KEY=/" .env && rm -f .env.bak
  fi
else
  echo "[1/4] Using existing .env"
fi

# 2. Check Docker & start backend services
echo "[2/4] Starting Docker Compose services and waiting for healthy /health..."
docker info >/dev/null 2>&1 || {
  echo "Error: Docker is not running. Start Docker Desktop / Docker Engine and re-run ./scripts/run_demo_local.sh" >&2
  exit 1
}

docker compose up -d --build --wait --wait-timeout 300 postgres qdrant neo4j redis redis-security app

HEALTHY=0
for _ in $(seq 1 30); do
  if BODY="$(curl -fsS "${API_URL}/health" 2>/dev/null)" && echo "$BODY" | grep -q '"status":"ok"'; then
    echo "      API is healthy: $BODY"
    HEALTHY=1
    break
  fi
  sleep 2
done
if [ "$HEALTHY" -ne 1 ]; then
  echo "Error: Timed out waiting for ${API_URL}/health to report status=ok." >&2
  exit 1
fi

# 3. Run one-shot prewarm
echo "[3/4] Running one-shot cache prewarm..."
docker compose up --exit-code-from prewarm prewarm || echo "Warning: prewarm exited non-zero; continuing."

if [ "$SKIP_STREAMLIT" -eq 1 ]; then
  echo "[4/4] --skip-streamlit specified. Backend is ready at ${API_URL}"
  exit 0
fi

# 4. Launch Streamlit locally
echo "[4/4] Launching Streamlit demo at http://127.0.0.1:8501 ..."
API_KEY_VAL="$(grep '^API_KEY=' .env | head -n 1 | cut -d'=' -f2- | tr -d '\r"'"'"'')"
export EVIDENCEFLOW_API_URL="$API_URL"
export API_KEY="$API_KEY_VAL"
export DEMO_MODE="true"

uv sync --frozen
exec uv run --frozen streamlit run src/evidenceflow/ui/streamlit_app.py --server.port 8501
