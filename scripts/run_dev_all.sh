#!/usr/bin/env bash
# Run every configuration on the dev split, one after the other.
#
#   bash scripts/run_dev_all.sh                 # all of them, the most important first
#   bash scripts/run_dev_all.sh vg_rag react    # only these
#   VG_QUOTE_MATCH=loose PREFIX=loose bash scripts/run_dev_all.sh vg_rag   # a variant, kept apart
#   DATASET=lofin EVAL_FILE=data/eval/lofin_numeric_50.jsonl BASE_CONFIG=configs/base_lofin.yaml \
#     PREFIX=lofin50 bash scripts/run_dev_all.sh vg_rag react   # another question set and index
#
# The dev split is used so that the test split stays untouched while the code still changes.
# Each run writes outputs/runs/dev_<name>.jsonl and outputs/reports/dev_<name>.json, and its
# full console output goes to outputs/logs/dev_<name>.log. After each run one line shows how
# every numeric question ended; at the end comes the table of all dev runs. A run that fails does not stop the
# rest. A run that was cut off continues where it stopped when started again; to run it from
# scratch (after a code change), delete its outputs/runs/dev_<name>.jsonl first.
#
# A machine that is taken away takes outputs/ with it. With SAVE_DIR set to a folder that
# outlives the machine (for example one on a mounted Google Drive), each run's results,
# report and log are copied there every two minutes and when the run ends, and a run found
# in SAVE_DIR but not on this machine is copied back before it starts and then continues:
#   SAVE_DIR=/content/drive/MyDrive/vg_rag_runs bash scripts/run_dev_all.sh vg_rag react
# After a code change, delete the run's file in SAVE_DIR/runs as well.
set -u

DATASET=${DATASET:-financebench}
EVAL_FILE=${EVAL_FILE:-data/eval/${DATASET}_dev.jsonl}
LLM_CONFIG=${LLM_CONFIG:-configs/llm_ollama.yaml}
BASE_CONFIG=${BASE_CONFIG:-configs/base.yaml}  # configs/base_lofin.yaml for the LOFin index
PREFIX=${PREFIX:-dev}  # run names are <PREFIX>_<name>; use another prefix for a variant
SAVE_DIR=${SAVE_DIR:-}  # a folder outside this machine; empty: keep results here only
SAVE_EVERY=${SAVE_EVERY:-120}  # seconds between two copies while a run is going

save_run() {  # copy what a run has written so far
  [ -n "$SAVE_DIR" ] || return 0
  local run=$1 src="outputs/runs/$1.jsonl"
  mkdir -p "$SAVE_DIR/runs" "$SAVE_DIR/reports" "$SAVE_DIR/logs" || return 0
  if [ -f "$src" ]; then
    # Only whole lines: the last line may be half written at this moment. The copy is
    # written under another name first, so the saved file is never a half copy either.
    head -n "$(($(wc -l < "$src")))" "$src" > "$SAVE_DIR/runs/$run.jsonl.part" &&
      mv -f "$SAVE_DIR/runs/$run.jsonl.part" "$SAVE_DIR/runs/$run.jsonl"
  fi
  [ -f "outputs/reports/$run.json" ] && cp -f "outputs/reports/$run.json" "$SAVE_DIR/reports/"
  [ -f "outputs/logs/$run.log" ] && cp -f "outputs/logs/$run.log" "$SAVE_DIR/logs/"
  return 0
}

restore_run() {  # bring back a run that was saved from a machine that is gone
  [ -n "$SAVE_DIR" ] || return 0
  local run=$1
  [ -f "outputs/runs/$run.jsonl" ] && return 0
  [ -f "$SAVE_DIR/runs/$run.jsonl" ] || return 0
  mkdir -p outputs/runs outputs/reports
  cp "$SAVE_DIR/runs/$run.jsonl" outputs/runs/
  [ -f "$SAVE_DIR/reports/$run.json" ] && cp "$SAVE_DIR/reports/$run.json" outputs/reports/
  echo "    restored $(($(wc -l < "outputs/runs/$run.jsonl"))) finished questions of $run from $SAVE_DIR"
}

declare -A COMMAND=(
  [vg_rag]="scripts/08_run_agent.py --mode vg_rag --numeric-only"
  [single_pass_slots]="scripts/08_run_agent.py --mode single_pass --numeric-only"
  [react]="scripts/08_run_agent.py --mode react --numeric-only"
  [retry_on_reject]="scripts/08_run_agent.py --mode retry --numeric-only"
  [self_eval]="scripts/08_run_agent.py --mode self_eval --numeric-only"
  [voting]="scripts/08_run_agent.py --mode voting --numeric-only"
  [hirec]="scripts/08_run_agent.py --mode hirec --numeric-only"
  [single_pass_slots_unchecked]="scripts/08_run_agent.py --mode single_pass --no-final-check --numeric-only"
  [closed_book]="scripts/06_run_extra_baselines.py --mode closed_book"
  [oracle]="scripts/06_run_extra_baselines.py --mode oracle"
  [single_pass]="scripts/03_run_baseline.py"
  [single_pass_verified]="scripts/04_run_vg_rag.py --experiment-config configs/experiments/single_pass_verified.yaml"
  [verify_loop]="scripts/04_run_vg_rag.py --mode vg_rag"
  # VG-RAG with the same 18 calls after the slot call, split differently between steps (T)
  # and candidates per step (N). Not in the default list: name them to run them.
  [vg_rag_t18_n1]="scripts/08_run_agent.py --mode vg_rag --numeric-only --max-steps 18 --candidates 1"
  [vg_rag_t9_n2]="scripts/08_run_agent.py --mode vg_rag --numeric-only --max-steps 9 --candidates 2"
)
ORDER=(vg_rag single_pass_slots react retry_on_reject self_eval voting hirec
  single_pass_slots_unchecked closed_book oracle single_pass single_pass_verified verify_loop)

if [ "$#" -gt 0 ]; then NAMES=("$@"); else NAMES=("${ORDER[@]}"); fi
if [ ! -f "$EVAL_FILE" ]; then
  echo "no dev file at $EVAL_FILE: run scripts/01_clean_and_prepare_data.py first"
  exit 1
fi

mkdir -p outputs/logs
echo "question file: $EVAL_FILE ($(wc -l < "$EVAL_FILE") questions) | base config: $BASE_CONFIG | LLM config: $LLM_CONFIG"
echo "run names: ${PREFIX}_<name> | quote check: ${VG_QUOTE_MATCH:-exact}"
[ -n "$SAVE_DIR" ] && echo "results are also copied to: $SAVE_DIR (every ${SAVE_EVERY}s)"
for name in "${NAMES[@]}"; do
  if [ -z "${COMMAND[$name]:-}" ]; then
    echo "unknown configuration: $name"
    continue
  fi
  log="outputs/logs/${PREFIX}_${name}.log"
  restore_run "${PREFIX}_${name}"
  echo "[$(date +%H:%M:%S)] start ${name}"
  keeper=""
  if [ -n "$SAVE_DIR" ]; then
    (while sleep "$SAVE_EVERY"; do save_run "${PREFIX}_${name}"; done) &
    keeper=$!
  fi
  # The command is split into words on purpose.
  # shellcheck disable=SC2086
  uv run python ${COMMAND[$name]} --dataset "$DATASET" --eval-file "$EVAL_FILE" \
    --base-config "$BASE_CONFIG" --llm-config "$LLM_CONFIG" --run-name "${PREFIX}_${name}" > "$log" 2>&1
  status=$?
  if [ -n "$keeper" ]; then
    kill "$keeper" 2> /dev/null
    wait "$keeper" 2> /dev/null
  fi
  save_run "${PREFIX}_${name}"
  echo "[$(date +%H:%M:%S)] done  ${name} (exit $status)"
  grep -E "Total samples|Numerical Accuracy|Avg Steps|Avg Latency" "$log" | sed 's/^/    /'
  # One mark per numeric question, in file order: C correct, W wrong, R refused. Printed now
  # so the outcome of every question is on screen even if the machine is lost later.
  if [ -f "outputs/runs/${PREFIX}_${name}.jsonl" ]; then
    uv run python scripts/10_compare_runs.py --compact --dataset "$DATASET" \
      --eval-file "$EVAL_FILE" --strip-prefix "${PREFIX}_" \
      --runs "outputs/runs/${PREFIX}_${name}.jsonl" \
      2>/dev/null | sed 's/^/    /'
  fi
done
echo "[$(date +%H:%M:%S)] all done"
# The same marks as a table with the question ids, then Cov, Acc and SelAcc of every dev run.
if ls outputs/runs/"${PREFIX}"_*.jsonl > /dev/null 2>&1; then
  uv run python scripts/10_compare_runs.py --dataset "$DATASET" --eval-file "$EVAL_FILE" \
    --strip-prefix "${PREFIX}_" --runs outputs/runs/"${PREFIX}"_*.jsonl 2>/dev/null
fi
