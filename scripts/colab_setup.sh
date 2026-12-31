#!/usr/bin/env bash
# Set up a fresh Colab machine for the FinanceBench runs, in one command from the Terminal tab.
#
#   bash scripts/colab_setup.sh                    # a T4 machine: everything
#   DEVICE=cpu bash scripts/colab_setup.sh         # a machine without a GPU: see the note below
#   SKIP_INDEX=1 bash scripts/colab_setup.sh       # no search index: enough for Closed-book and Oracle
#
# Steps: (1) the project's libraries, (2) Ollama, started with the context length of the LLM
# config, (3) the model, (4) the FinanceBench files, (5) the fixed set of 52 numeric questions,
# checked against the id list in the repo, (6) the search index, (7) one test call, with a
# check that the model is loaded with the configured context length.
# A step whose result is already there is skipped, so the script can be run again after a
# disconnect. It starts no run: its last lines print the command for that.
#
# Without a GPU the index of the 160 FinanceBench chunks takes about 45 minutes instead of
# seconds, and one model call takes longer than the 120 s `timeout_seconds` of
# configs/llm_ollama.yaml, so step 7 stops. Copy that file, raise `timeout_seconds` (900 was
# enough on a 2-core Colab machine) and pass the copy as LLM_CONFIG.
set -u

LLM_CONFIG=${LLM_CONFIG:-configs/llm_ollama.yaml}
DEVICE=${DEVICE:-cuda}
PY=${PY:-uv run python}
OLLAMA_URL=${OLLAMA_URL:-http://127.0.0.1:11434}
OLLAMA_LOG=${OLLAMA_LOG:-/content/ollama.log}
MANIFEST=data/eval/fixed_sets/financebench_numeric.json
EVAL_FILE=data/eval/financebench_numeric.jsonl
INDEX_MARK=storage/.financebench_indexed
MODEL=${LLM_MODEL:-$(sed -n 's/^model:[ ]*//p' "$LLM_CONFIG" | tr -d '\r')}
NUM_CTX=$(sed -n 's/^num_ctx:[ ]*//p' "$LLM_CONFIG" | tr -d '\r')
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"

step() { echo "[$1/7] $(date +%H:%M:%S) $2"; }
fail() {
  echo "      STOP: $1"
  exit 1
}
server_up() { curl -sf "$OLLAMA_URL/api/version" > /dev/null; }

[ -f "$MANIFEST" ] || fail "no id list at $MANIFEST: check out a branch that has it"
[ -n "$MODEL" ] && [ -n "$NUM_CTX" ] || fail "model or num_ctx not found in $LLM_CONFIG"

step 1 "libraries"
if [ "$PY" = "uv run python" ]; then
  command -v uv > /dev/null || pip install -q uv || fail "uv could not be installed"
  uv sync --frozen || fail "uv sync failed"
else
  echo "      skipped: PY is '$PY', its packages are taken as installed"
fi

step 2 "Ollama, context length $NUM_CTX"
if ! command -v ollama > /dev/null; then
  apt-get -qq install -y zstd > /dev/null
  curl -fsSL https://ollama.com/install.sh | sh || fail "Ollama could not be installed"
fi
if server_up; then
  echo "      a server is already running; step 7 checks its context length"
else
  # The context length is fixed when the server starts: a server started without it loads
  # the model with a smaller window, and long prompts are then cut without any error.
  OLLAMA_CONTEXT_LENGTH=$NUM_CTX nohup ollama serve > "$OLLAMA_LOG" 2>&1 &
  for _ in $(seq 60); do
    server_up && break
    sleep 1
  done
  server_up || fail "the Ollama server did not start: see $OLLAMA_LOG"
fi

step 3 "model $MODEL"
ollama pull "$MODEL" > /dev/null 2>&1 || fail "ollama pull $MODEL failed"
ollama list | sed 's/^/      /'

step 4 "FinanceBench files"
if [ -f data/eval/financebench_dev.jsonl ] && [ -f data/eval/financebench_test.jsonl ] &&
  [ -f data/processed/financebench_chunks.jsonl ]; then
  echo "      already there"
else
  $PY scripts/00_crawl_raw_data.py --dataset financebench || fail "download failed"
  $PY scripts/01_clean_and_prepare_data.py --dataset financebench || fail "preparation failed"
fi

step 5 "the fixed set of 52 numeric questions"
$PY scripts/12_make_fixed_set.py merge --name financebench_numeric \
  --inputs data/eval/financebench_dev.jsonl data/eval/financebench_test.jsonl || fail "merge failed"
if ! git diff --quiet -- "$MANIFEST"; then
  git diff --stat -- "$MANIFEST"
  fail "the rebuilt id list differs from the one in the repo: the questions are not the same set"
fi
echo "      the rebuilt id list equals the one in the repo"

step 6 "search index on $DEVICE"
if [ -n "${SKIP_INDEX:-}" ]; then
  echo "      skipped (SKIP_INDEX is set)"
elif [ -f "$INDEX_MARK" ]; then
  echo "      already built (delete $INDEX_MARK to build it again)"
else
  $PY scripts/02_build_index.py --dataset financebench --device "$DEVICE" --recreate || fail "indexing failed"
  touch "$INDEX_MARK"
fi

step 7 "one test call"
$PY scripts/09_check_llm.py --llm-config "$LLM_CONFIG" --strict ||
  fail "a test call got no reply (see above). Without a GPU, raise timeout_seconds in a copy of $LLM_CONFIG and pass the copy as LLM_CONFIG"
loaded=$(curl -sf "$OLLAMA_URL/api/ps" |
  python3 -c "import json,sys; m=json.load(sys.stdin).get('models',[]); print(m[0].get('context_length','') if m else '')")
if [ "$loaded" != "$NUM_CTX" ]; then
  echo "      the model is loaded with context length '$loaded'; $LLM_CONFIG asks for $NUM_CTX"
  fail "while no run is going: pkill -x ollama, then run this script again"
fi
echo "      loaded context length: $loaded"

cat << EOF
[done] $(date +%H:%M:%S) the machine is ready.
Run one method at a time: on a T4 the model server and one run fill the memory.
Start the runs in the background, the most important first, and read each result line as it appears:
  EMBEDDER_DEVICE=$DEVICE DATASET=financebench EVAL_FILE=$EVAL_FILE PREFIX=fb52r \\
    nohup bash scripts/run_dev_all.sh vg_rag single_pass_slots_unchecked single_pass_slots react \\
    retry_on_reject voting self_eval hirec closed_book oracle > /content/fb52r.log 2>&1 &
  tail -f /content/fb52r.log
Put SAVE_DIR=<a folder on a mounted Google Drive> in front to keep the results when the machine is lost.
EOF
