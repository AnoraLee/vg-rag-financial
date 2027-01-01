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
# Each run writes canonical production artifacts:
#   outputs/runs/<dataset>__<split>__<method>__<model>[__<tag>].jsonl
#   outputs/reports/<dataset>__<split>__<method>__<model>[__<tag>].json
#   outputs/reports/<dataset>__<split>__<method>__<model>[__<tag>].md
#   outputs/logs/<dataset>__<split>__<method>__<model>[__<tag>].log
# Set PREFIX=<name> only if you want legacy <PREFIX>_<method> filenames.
# After each run one line shows how every numeric question ended; at the end comes the table of
# all runs in this batch, saved to outputs/reports/comparison__*.md. A run that fails does not
# stop the rest. A run that was cut off continues where it stopped when started again; to run it
# from scratch (after a code change), delete its outputs/runs/<run>.jsonl first.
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
base_args=()
if [ -n "${BASE_CONFIG:-}" ]; then base_args=(--base-config "$BASE_CONFIG"); fi
HAS_PREFIX=0
if [ -n "${PREFIX:-}" ]; then HAS_PREFIX=1; fi
TAG=${TAG:-}
SAVE_DIR=${SAVE_DIR:-}  # a folder outside this machine; empty: keep results here only
SAVE_EVERY=${SAVE_EVERY:-120}  # seconds between two copies while a run is going

MODEL_RAW=${LLM_MODEL:-$(sed -n 's/^model:[ ]*//p' "$LLM_CONFIG" | head -n 1 | tr -d '\r"' | xargs)}
[ -n "$MODEL_RAW" ] || MODEL_RAW=$(basename "$LLM_CONFIG" .yaml)
MODEL_SLUG=$(printf '%s' "$MODEL_RAW" | tr '[:upper:]' '[:lower:]' | sed -E 's#[:/_[:space:]]+#-#g; s#[^a-z0-9.-]+#-#g; s#-+#-#g; s#^[.-]+##; s#[.-]+$##')
EVAL_STEM=$(basename "$EVAL_FILE" .jsonl)
SPLIT=${EVAL_STEM#"${DATASET}_"}
TAG_SLUG=""
if [ -n "$TAG" ]; then
  TAG_SLUG=$(printf '%s' "$TAG" | tr '[:upper:]' '[:lower:]' | sed -E 's#[:/_[:space:]]+#-#g; s#[^a-z0-9.-]+#-#g; s#-+#-#g; s#^[.-]+##; s#[.-]+$##')
fi

run_name_for() {
  local name=$1
  if [ "$HAS_PREFIX" -eq 1 ]; then
    printf '%s_%s' "$PREFIX" "$name"
  elif [ -n "$TAG_SLUG" ]; then
    printf '%s__%s__%s__%s__%s' "$DATASET" "$SPLIT" "$name" "$MODEL_SLUG" "$TAG_SLUG"
  else
    printf '%s__%s__%s__%s' "$DATASET" "$SPLIT" "$name" "$MODEL_SLUG"
  fi
}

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
  [ -f "outputs/reports/$run.md" ] && cp -f "outputs/reports/$run.md" "$SAVE_DIR/reports/"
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
  [ -f "$SAVE_DIR/reports/$run.md" ] && cp "$SAVE_DIR/reports/$run.md" outputs/reports/
  echo "    restored $(($(wc -l < "outputs/runs/$run.jsonl"))) finished questions of $run from $SAVE_DIR"
}

ORDER=(vg_rag single_pass_slots react retry_on_reject self_eval voting hirec
  single_pass_slots_unchecked closed_book oracle single_pass single_pass_verified verify_loop)

if [ "$#" -gt 0 ]; then NAMES=("$@"); else NAMES=("${ORDER[@]}"); fi
if [ ! -f "$EVAL_FILE" ]; then
  echo "no dev file at $EVAL_FILE: run scripts/01_clean_and_prepare_data.py first"
  exit 1
fi

mkdir -p outputs/logs outputs/reports
echo "question file: $EVAL_FILE ($(wc -l < "$EVAL_FILE") questions) | base config: ${BASE_CONFIG:-dataset default} | LLM config: $LLM_CONFIG"
if [ "$HAS_PREFIX" -eq 1 ]; then
  echo "run names: ${PREFIX}_<method> | quote check: ${VG_QUOTE_MATCH:-exact}"
else
  echo "run names: ${DATASET}__${SPLIT}__<method>__${MODEL_SLUG}${TAG_SLUG:+__$TAG_SLUG} | quote check: ${VG_QUOTE_MATCH:-exact}"
fi
[ -n "$SAVE_DIR" ] && echo "results are also copied to: $SAVE_DIR (every ${SAVE_EVERY}s)"
failed=0
batch_runs=()
for name in "${NAMES[@]}"; do
  preset=$name
  if [ "$name" = single_pass ]; then preset=baseline; fi
  run_name=$(run_name_for "$name")
  log="outputs/logs/${run_name}.log"
  restore_run "$run_name"
  echo "[$(date +%H:%M:%S)] start ${name} (${run_name})"
  keeper=""
  if [ -n "$SAVE_DIR" ]; then
    (while sleep "$SAVE_EVERY"; do save_run "$run_name"; done) &
    keeper=$!
  fi
  uv run vg-rag run "$preset" --dataset "$DATASET" --eval-file "$EVAL_FILE" \
    --llm "$LLM_CONFIG" --run-name "$run_name" -- "${base_args[@]}" > "$log" 2>&1
  status=$?
  if [ "$status" -ne 0 ]; then failed=1; fi
  if [ -n "$keeper" ]; then
    kill "$keeper" 2> /dev/null
    wait "$keeper" 2> /dev/null
  fi
  save_run "$run_name"
  echo "[$(date +%H:%M:%S)] done  ${name} (exit $status)"
  grep -E "Total samples|Numerical Accuracy|Avg Steps|Avg Latency" "$log" | sed 's/^/    /'
  # One mark per numeric question, in file order: C correct, W wrong, R refused. Printed now
  # so the outcome of every question is on screen even if the machine is lost later.
  if [ -f "outputs/runs/${run_name}.jsonl" ]; then
    batch_runs+=("outputs/runs/${run_name}.jsonl")
    strip_args=()
    if [ "$HAS_PREFIX" -eq 1 ]; then strip_args=(--strip-prefix "${PREFIX}_"); fi
    uv run python scripts/10_compare_runs.py --compact --dataset "$DATASET" \
      --eval-file "$EVAL_FILE" "${strip_args[@]}" \
      --runs "outputs/runs/${run_name}.jsonl" \
      2>/dev/null | sed 's/^/    /'
  fi
done
echo "[$(date +%H:%M:%S)] all done"
# The same marks as a table with the question ids, then Cov, Acc and SelAcc of every run.
if [ "${#batch_runs[@]}" -gt 0 ]; then
  strip_args=()
  if [ "$HAS_PREFIX" -eq 1 ]; then
    strip_args=(--strip-prefix "${PREFIX}_")
    cmp_out="outputs/reports/comparison__${PREFIX}.md"
  else
    cmp_out="outputs/reports/comparison__${DATASET}__${SPLIT}__${MODEL_SLUG}${TAG_SLUG:+__$TAG_SLUG}.md"
  fi
  uv run python scripts/10_compare_runs.py --dataset "$DATASET" --eval-file "$EVAL_FILE" \
    "${strip_args[@]}" --output "$cmp_out" --runs "${batch_runs[@]}" || failed=1
  if [ -n "$SAVE_DIR" ] && [ -f "$cmp_out" ]; then
    mkdir -p "$SAVE_DIR/reports" && cp -f "$cmp_out" "$SAVE_DIR/reports/"
  fi
fi
exit "$failed"
