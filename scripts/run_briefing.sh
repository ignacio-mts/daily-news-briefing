#!/usr/bin/env bash
#
# One-shot runner for the daily news briefing.
#
# Intended for a Cursor scheduled Automation (or any host/cron scheduler): it
# runs the pipeline exactly once, then exits with the pipeline's status code.
# Text and voice default to OpenRouter. Export LLM_BACKEND / TTS_BACKEND /
# BEDROCK_REGION before calling this script to override those defaults.
#
# API keys and email credentials are read from the environment. On a Cursor
# Cloud Agent these come from Secrets (injected as env vars); locally a .env
# file also works (load_dotenv does not override real env vars).
#
# Required secrets/env vars:
#   OPENROUTER_API_KEY         (text stages + TTS voice -> OpenRouter; default)
#   (for Amazon Bedrock text: LLM_BACKEND=bedrock + AWS_BEARER_TOKEN_BEDROCK)
#   GMAIL_SENDER, GMAIL_APP_PASSWORD, GMAIL_RECIPIENT   (email delivery)
# Optional: TYPESAFE_API_KEY (Jev filter). Missing key keeps the current path.
#
set -euo pipefail

cd "$(dirname "$0")/.."

# uv may live in ~/.local/bin right after the environment install step, before a
# fresh shell has picked it up on PATH.
export PATH="$HOME/.local/bin:$PATH"

# Non-secret backend selection. Override by exporting these before calling.
export LLM_BACKEND="${LLM_BACKEND:-openrouter}"
export BEDROCK_REGION="${BEDROCK_REGION:-us-east-1}"
export TTS_BACKEND="${TTS_BACKEND:-openrouter}"

echo "[run_briefing] $(date -u +%FT%TZ) starting (LLM=${LLM_BACKEND}, TTS=${TTS_BACKEND})"
uv run python getnews.py
