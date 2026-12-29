#!/usr/bin/env bash
#
# Deploy / update the news-briefing container on this host (e.g. a NAS).
#
# Run this ON the NAS, from the repo root, after cloning once.
# Cloná tu copia (fork o "Use this template") o este repo público.
# No uses un repo privado del autor.
#     git clone https://github.com/<tu-usuario>/<tu-repo>.git
#     cd <tu-repo>
#     # o: git clone https://github.com/ignacio-mts/daily-news-briefing.git
#     cp .env.example .env      # fill in your keys (see below)
#     ./scripts/deploy_nas.sh            # build + start (daily at 06:30 AR)
#     ./scripts/deploy_nas.sh --test     # same, then run one briefing now
#
# Required in .env (see .env.example):
#   OPENROUTER_API_KEY, GMAIL_SENDER, GMAIL_APP_PASSWORD, GMAIL_RECIPIENT
# (LLM_BACKEND / TTS_BACKEND default to openrouter. For Amazon Bedrock set
#  LLM_BACKEND=bedrock + AWS_BEARER_TOKEN_BEDROCK [+ BEDROCK_REGION].)
# Optional: TYPESAFE_API_KEY — Jev closed-ended filter (section, deal/lifestyle
# reject, ambiguous duplicates, quote eligibility). Omit it and the briefing
# keeps the current path. JEV_MODEL defaults to jev-1.13.0.
#
set -euo pipefail
cd "$(dirname "$0")/.."

RUN_TEST=false
[ "${1:-}" = "--test" ] && RUN_TEST=true

# docker compose v2 (plugin) or legacy docker-compose.
if docker compose version >/dev/null 2>&1; then
  COMPOSE="docker compose"
elif command -v docker-compose >/dev/null 2>&1; then
  COMPOSE="docker-compose"
else
  echo "ERROR: Docker Compose not found. Install Docker + Compose on the NAS first." >&2
  exit 1
fi

if [ ! -f .env ]; then
  echo "ERROR: .env not found in $(pwd)." >&2
  echo "Create it first:  cp .env.example .env  then add your keys." >&2
  exit 1
fi

echo "[deploy] updating to latest main (if this is a git checkout)..."
git pull --ff-only origin main 2>/dev/null || echo "[deploy] skip pull (not a git checkout or offline)."

echo "[deploy] building image and starting container (scheduled daily at 06:30 AR)..."
$COMPOSE up -d --build

if [ "$RUN_TEST" = true ]; then
  echo "[deploy] running one briefing now (RUN_ONCE) — this can take 15-25 min..."
  $COMPOSE run --rm -e RUN_ONCE=true news-briefing
fi

echo "[deploy] done."
echo "[deploy] check the schedule / logs with:  $COMPOSE logs -f"
