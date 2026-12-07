#!/usr/bin/env bash
# One Snake duel research session on the worker machine, as root:
#   run_session.sh NAME CAP_USD [--smoke]
# DeepSeek V4.1 Flash as Terminus-2 (Harbor, docker box), the network variant, the release r1.
# A watchdog reads the OpenRouter key's usage every 60 s and stops Harbor if the session's model spend
# passes CAP_USD (the harness then closes the session normally). Records sync to GCS every 10 minutes
# and at the end. The machine is not shut down here: grading and the results pull come next.
set -uo pipefail
NAME="$1"; CAP="$2"; shift 2
BENCH=/opt/snakeduel/gar/bench
OUT=/opt/gar/sessions/$NAME
LOG=/opt/gar/sessions/$NAME.log
GCS="${GCS_ROOT:?set GCS_ROOT to your gs:// prefix}/gar_sessions"
MODEL=openrouter/deepseek/deepseek-v4.1-flash-1017
mkdir -p /opt/gar/sessions

usage() {
  curl -s -H "Authorization: Bearer $(tr -d '[:space:]' < /root/or_key)" https://openrouter.ai/api/v1/key \
    | python3 -c "import json,sys; print(json.load(sys.stdin)['data']['usage'])"
}
START_USAGE=$(usage)
echo "SESSION $NAME START $(date -u +%FT%TZ) openrouter_usage=$START_USAGE cap=$CAP" | tee -a "$LOG"

cd "$BENCH"
HARNESS_HARBOR=/opt/gar/harbor-venv/bin/harbor python3 -m harness run snake network \
  --release /opt/gar/releases/r1 --out "$OUT" --model "$MODEL" --key-file /root/or_key \
  --model-info '{"max_input_tokens":1048576,"max_output_tokens":32768,"input_cost_per_token":3e-7,"output_cost_per_token":1.2e-6}' \
  --agent-kwarg 'llm_call_kwargs={"extra_body":{"provider":{"order":["google-vertex/global"],"allow_fallbacks":false}}}' \
  --backend-option worker_python=/usr/bin/python3 --backend-option worker_user=arworker \
  "$@" --execute >> "$LOG" 2>&1 &
RUN=$!

while kill -0 "$RUN" 2>/dev/null; do
  sleep 60
  NOW=$(usage)
  SPENT=$(python3 -c "print(round($NOW - $START_USAGE, 4))")
  echo "WATCH $(date -u +%FT%TZ) model_spend=$SPENT" >> "$LOG"
  if python3 -c "import sys; sys.exit(0 if $NOW - $START_USAGE > $CAP else 1)"; then
    echo "CAP REACHED $(date -u +%FT%TZ) spend=$SPENT: stopping Harbor" | tee -a "$LOG"
    pkill -TERM -f "harbor run -p $OUT/task" || true
  fi
  if [ $(( $(date +%s) % 600 )) -lt 60 ]; then
    gsutil -q -m rsync -r -x '.*/games/.*' "$OUT" "$GCS/$NAME" || true
  fi
done
wait "$RUN"; CODE=$?
END_USAGE=$(usage)
echo "SESSION $NAME EXIT $CODE $(date -u +%FT%TZ) model_spend=$(python3 -c "print(round($END_USAGE - $START_USAGE, 4))")" | tee -a "$LOG"
gsutil -q -m rsync -r -x '.*/games/.*' "$OUT" "$GCS/$NAME" || true
gsutil -q cp "$LOG" "$GCS/$NAME.log" || true
