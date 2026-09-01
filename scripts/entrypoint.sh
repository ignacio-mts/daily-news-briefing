#!/usr/bin/env bash
#
# Container entrypoint for the News Briefing pipeline.
#
# Two modes (selected via env vars):
#   RUN_ONCE=true            → run the pipeline once and exit (good for a host
#                              scheduler, e.g. the NAS task scheduler, or testing).
#   RUN_ONCE=false (default) → stay up and run once per day at RUN_AT_UTC.
#
# RUN_AT_UTC is "HH:MM" in UTC (default 08:07 UTC = 05:07 America/Argentina/Buenos_Aires).
set -euo pipefail

cd /app

run_pipeline() {
  echo "[entrypoint] $(date -u +%FT%TZ) — starting briefing run"
  if uv run python getnews.py; then
    echo "[entrypoint] $(date -u +%FT%TZ) — run finished OK"
  else
    echo "[entrypoint] $(date -u +%FT%TZ) — run FAILED (exit $?)" >&2
  fi
}

if [ "${RUN_ONCE:-false}" = "true" ]; then
  run_pipeline
  exit 0
fi

RUN_AT_UTC="${RUN_AT_UTC:-08:07}"
echo "[entrypoint] scheduled mode — running daily at ${RUN_AT_UTC} UTC"

while true; do
  now="$(date -u +%s)"
  target="$(date -u -d "today ${RUN_AT_UTC}" +%s)"
  if [ "${target}" -le "${now}" ]; then
    target="$(date -u -d "tomorrow ${RUN_AT_UTC}" +%s)"
  fi
  sleep_s="$(( target - now ))"
  echo "[entrypoint] next run in ${sleep_s}s (at ${RUN_AT_UTC} UTC)"
  sleep "${sleep_s}"
  run_pipeline || true
done
