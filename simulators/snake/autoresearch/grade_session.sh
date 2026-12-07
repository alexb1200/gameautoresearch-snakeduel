#!/usr/bin/env bash
# Host-private grading of one session's submitted network on a grading machine (an n2-standard-8, the type
# every language-model tournament ran on), as root from /opt/snakeduel:
#   grade_session.sh NAME PART [OPPONENTS]
# PART names this machine's share (e.g. part1); OPPONENTS is a comma list for arena.py --only (all if omitted).
# Inputs, pulled from GCS: the session's records (research/ledger.json and jobs/<run>/package) and the
# release's private opponents. Plays its share of contract.grade_schedule() (20 private seeds x 2 seats per
# opponent, two games at a time, as in those tournaments), syncs grade-PART/ back. Parts are merged with
# arena.merge_grades, which requires every scheduled game exactly once.
set -euo pipefail
NAME="$1"; PART="$2"; ONLY="${3:-}"
GCS="${GCS_ROOT:?set GCS_ROOT to your gs:// prefix}/gar_sessions"
WORK=/opt/gar/grading/$NAME
mkdir -p "$WORK/research" "$WORK/private" "$WORK/grade-$PART"
gsutil -q -m rsync -r "$GCS/$NAME/research" "$WORK/research"
gsutil -q -m rsync -r "$GCS/releases/r1/private" "$WORK/private"
python3 /opt/snakeduel/gar/bench/simulators/snake/autoresearch/submitted.py "$WORK/research" > "$WORK/submitted.txt"
read -r RUN SHA < "$WORK/submitted.txt"
echo "GRADE $NAME $PART run=$RUN package=$SHA only=${ONLY:-all} START $(date -u +%FT%TZ)" | tee -a "$WORK/grade-$PART.log"
cd /opt/snakeduel/gar/bench
python3 simulators/snake/autoresearch/arena.py --package "$WORK/research/jobs/$RUN/package" \
  --opponents "$WORK/private/opponents" --schedule grade --out "$WORK/grade-$PART" ${ONLY:+--only "$ONLY"} \
  >> "$WORK/grade-$PART.log" 2>&1
echo "GRADE $NAME $PART END $(date -u +%FT%TZ)" | tee -a "$WORK/grade-$PART.log"
gsutil -q -m rsync -r -x '.*/games/.*' "$WORK/grade-$PART" "$GCS/$NAME/grade-$PART"
gsutil -q cp "$WORK/grade-$PART.log" "$GCS/$NAME/grade-$PART.log"
