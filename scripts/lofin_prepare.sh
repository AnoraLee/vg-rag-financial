#!/usr/bin/env bash
# Prepare the LOFin fixed question set on a fresh machine. No GPU is needed.
#
#   bash scripts/lofin_prepare.sh                      # the 50-question set
#   PY="uv run python" bash scripts/lofin_prepare.sh   # inside the project's uv environment
#   ARCHIVE=/path/to/LOFin-1.4k_pdfs.tar.gz bash scripts/lofin_prepare.sh   # an archive already on disk
#
# Steps: (1) the question files from Hugging Face, (2) the fixed set, checked against the id
# list in the repo, (3) the PDFs the set needs, copied out of the benchmark's 22.5 GB archive
# while it streams in, so the archive itself is never stored, (4) one chunk per PDF page in
# data/processed/lofin_chunks.jsonl, with the checks of scripts/13_build_lofin_corpus.py.
# With SKIP_PDFS=1 steps 1 and 2 are checked and step 3 is skipped (the PDFs are already there).
# Needs: pymupdf, gdown, huggingface_hub and the packages the repo's scripts import.
set -u

SIZE=${SIZE:-50}
PY=${PY:-python}
MANIFEST=data/eval/fixed_sets/lofin_numeric_${SIZE}.json
EVAL_FILE=data/eval/lofin_numeric_${SIZE}.jsonl
# Ticker -> company name: the questions write the name, the documents are named by ticker.
NAMES=${NAMES:-data/eval/fixed_sets/lofin_company_names.json}
# LOFin-1.4k_pdfs.tar.gz in the Google Drive folder linked from the benchmark's repository.
ARCHIVE_ID=${ARCHIVE_ID:-1jCLEmpz7xE9pob81GOXhI21oYwnP5cfR}
REVISION=93df3a9f93ded87b46cb5155f9026e8e76d8a2b6

if [ ! -f "$MANIFEST" ]; then
  echo "no id list at $MANIFEST: only committed fixed sets can be prepared"
  exit 1
fi

echo "[1/4] $(date +%H:%M:%S) question files from Hugging Face"
$PY -c "from huggingface_hub import snapshot_download; snapshot_download('HYdsl/Open-domain_Financial_QA', repo_type='dataset', revision='$REVISION', local_dir='data/raw/lofin/hf')" > /dev/null || exit 1

echo "[2/4] $(date +%H:%M:%S) the fixed set of $SIZE questions"
$PY scripts/12_make_fixed_set.py lofin --size "$SIZE" || exit 1
if ! git diff --quiet -- "$MANIFEST"; then
  echo "the rebuilt id list differs from the one in the repo: stop"
  git diff --stat -- "$MANIFEST"
  exit 1
fi
echo "      the rebuilt id list equals the one in the repo"

echo "[3/4] $(date +%H:%M:%S) the PDFs of the set"
if [ -n "${SKIP_PDFS:-}" ]; then
  extracted=skipped
elif [ -n "${ARCHIVE:-}" ]; then
  $PY scripts/13_build_lofin_corpus.py extract --archive "$ARCHIVE" --manifest "$MANIFEST"
  extracted=$?
else
  # The reader stops as soon as it has every file, which ends the download early: only the
  # reader's exit code counts.
  gdown "$ARCHIVE_ID" -O - --quiet | $PY scripts/13_build_lofin_corpus.py extract --archive - --manifest "$MANIFEST"
  extracted=${PIPESTATUS[1]}
fi
echo "      extract exit code: $extracted; PDFs on disk: $(ls data/raw/lofin/pdfs 2>/dev/null | wc -l)"

echo "[4/4] $(date +%H:%M:%S) one chunk per page"
NAME_ARGS=()
[ -f "$NAMES" ] && NAME_ARGS=(--company-names "$NAMES")
$PY scripts/13_build_lofin_corpus.py build --manifest "$MANIFEST" --eval-file "$EVAL_FILE" \
  ${NAME_ARGS[@]+"${NAME_ARGS[@]}"} --allow-missing
built=$?
echo "[done] $(date +%H:%M:%S) build exit code: $built"
exit "$built"
