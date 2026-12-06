#!/usr/bin/env bash
# Baselines on the v2 settings: the LLM router, vector-only RAG and P2 (TF-IDF) with the Llama
# answer step on the v2 template and paraphrase test splits, one runner command per router, so
# the three share a job, a GPU and a commit. Then the token and end-to-end table (E2E.md).
#
# Submit from the repo root:              bash scripts/sol/run_baselines_v2.sbatch
# Another partition:                      PARTITION=general bash scripts/sol/run_baselines_v2.sbatch
# Run with bash, the script submits itself with sbatch and the partition below. (Plain sbatch
# works too, but then pass the partition yourself and create logs/ first:
#   mkdir -p logs && sbatch --partition=public scripts/sol/run_baselines_v2.sbatch)
#
# Settings are those of run_v2.sbatch: data/workload_v2, notes data/generated_v2,
# config/results-demo-v1.yaml (top_k 5, 8,192 evidence tokens), --split test, 3 timing repeats,
# Llama-3.1-8B-Instruct in bf16. llm_router and p2_tfidf use --sources reference, as the v2 run
# did. vector_only needs a FAISS notes source, so it runs with --sources faiss on a BGE index
# of the same v2 notes; the index is built here when it is missing or was built from other notes.
#
# Resumable: a router whose results are complete (sol_v2 complete) is skipped, and an incomplete
# one is rerun from scratch. After a timeout, submit again. A failing router does not stop the
# others; the job then exits 1 without the table.
#
# Outputs in outputs/runs/baselines-v2/:
#   versions.txt                     python and package versions of the env
#   index-command.txt                how the FAISS index was built (when this job built it)
#   template-test/parts/<router>/    runner output per router, with command.txt and run.json
#   paraphrase-test/parts/<router>/  the same on the paraphrase test split
#   paraphrase-test/models/          P2 model trained on v2 dev + train-family paraphrases
#   E2E.md                           per router: answer, routing and total LLM input tokens,
#                                    end-to-end ms and planning share (clinrag.eval.e2e_summary)
#
# (The #SBATCH lines must stay above any command, or Slurm ignores them.)
#
#SBATCH --job-name=clinrag-baselines-v2
#SBATCH --account=class_cse59885525fall2026
#SBATCH --qos=class
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/baselines-v2-%j.out

# ---- Settings -----------------------------------------------------------------------------
PARTITION="${PARTITION:-public}"
# -------------------------------------------------------------------------------------------

set -euo pipefail

# Outside a Slurm job: submit this script from the repo root with the chosen partition and exit.
if [ -z "${SLURM_JOB_ID:-}" ]; then
    REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
    mkdir -p "$REPO_ROOT/logs"
    exec sbatch --partition="$PARTITION" --chdir="$REPO_ROOT" "$REPO_ROOT/scripts/sol/run_baselines_v2.sbatch" "$@"
fi

# Inside the job the script runs from a spool copy, so find the repo from the working directory.
if [ ! -f pyproject.toml ] || [ ! -f scripts/sol/common.sh ]; then
    echo "Run from the repo root (working directory is $PWD)" >&2
    exit 1
fi
# shellcheck source=scripts/sol/common.sh
source scripts/sol/common.sh
activate_env

CONFIG="config/results-demo-v1.yaml"
NOTES="data/generated_v2"
WORKLOAD="data/workload_v2"
PARAPHRASES="$WORKLOAD/paraphrase"
INDEX="data/faiss_index_v2"
RUN="outputs/runs/baselines-v2"
ROUTERS=(llm_router vector_only p2_tfidf)
ANSWER=(--answerer llama --llm-dtype bf16 --config "$CONFIG" --split test --repeats 3 --no-analysis)
REFERENCE=(--sources reference --tables-dir data/mimic-iv-demo --notes-dir "$NOTES")
FAISS=(--sources faiss --tables-dir data/mimic-iv-demo --index-dir "$INDEX")

echo "Job $SLURM_JOB_ID on $(hostname), partition ${SLURM_JOB_PARTITION:-?}, started $(date)"
echo "Commit $(git rev-parse HEAD 2>/dev/null || echo unknown), HF_HOME=$HF_HOME"
nvidia-smi
python -c 'import torch; assert torch.cuda.is_available(), "no GPU visible to torch"; print("torch", torch.__version__, torch.cuda.get_device_name(0))'

for f in "$CONFIG" "$WORKLOAD/test.jsonl" "$WORKLOAD/dev.jsonl" "$PARAPHRASES/test.jsonl" \
         "$NOTES/discharge.csv.gz" "$NOTES/note_concepts.csv.gz" data/mimic-iv-demo/hosp; do
    if [ ! -e "$f" ]; then
        echo "Missing $f; run bash scripts/sol/prepare_data.sh first" >&2
        exit 1
    fi
done

mkdir -p "$RUN"
python - > "$RUN/versions.txt" <<'EOF'
import sys

import duckdb
import faiss
import sentence_transformers
import sklearn
import torch
import transformers

print("python", sys.version.split()[0])
for module in (torch, transformers, sentence_transformers, faiss, duckdb, sklearn):
    print(module.__name__, module.__version__)
print("gpu", torch.cuda.get_device_name(0))
EOF
cat "$RUN/versions.txt"

# ---- FAISS index over the v2 notes (vector_only) ------------------------------------------
# notes.sha256 records which notes file the index was built from; another file means rebuild.
notes_sha="$(sha256sum "$NOTES/discharge.csv.gz" | cut -d' ' -f1)"
if [ -f "$INDEX/notes.faiss" ] && [ -f "$INDEX/chunks.json" ] \
        && [ "$(cat "$INDEX/notes.sha256" 2>/dev/null)" = "$notes_sha" ]; then
    echo "== FAISS index $INDEX: present for these notes, not rebuilt"
else
    echo "== FAISS index $INDEX: building from $NOTES/discharge.csv.gz, started $(date)"
    build=(python -c 'import sys; from clinrag.sources.faiss_notes import FaissNotesSource; print("indexed chunks:", FaissNotesSource.build(csv_path=sys.argv[1], index_dir=sys.argv[2], model_name="BAAI/bge-base-en-v1.5", chunk_words=180, overlap_words=30, batch_size=32).total_notes())' "$NOTES/discharge.csv.gz" "$INDEX.building")
    rm -rf "$INDEX.building"
    "${build[@]}"
    echo "$notes_sha" > "$INDEX.building/notes.sha256"
    rm -rf "$INDEX"
    mv "$INDEX.building" "$INDEX"
    echo "${build[*]/%$INDEX.building/$INDEX}" > "$RUN/index-command.txt"
    # Results on an older index are not results on this one.
    rm -rf "$RUN/template-test/parts/vector_only" "$RUN/paraphrase-test/parts/vector_only"
fi

failed=()

# run_router SPLIT_DIR QUESTIONS ROUTER [extra runner args...]
run_router() {
    local split_dir="$1" questions="$2" router="$3"
    shift 3
    local part="$RUN/$split_dir/parts/$router"
    if python -m clinrag.eval.sol_v2 complete --part "$part" --router "$router" --questions "$questions" \
            --answerer llama-3.1-8b-instruct --llm-dtype bf16; then
        echo "== $split_dir $router: already complete, skipped"
        return 0
    fi
    rm -rf "$part"
    mkdir -p "$part"
    local sources=("${REFERENCE[@]}")
    if [ "$router" = vector_only ]; then
        sources=("${FAISS[@]}")
    fi
    local cmd=(python -m clinrag.eval.runner "${sources[@]}" "${ANSWER[@]}" --routers "$router" --out "$part" "$@")
    echo "${cmd[*]}" > "$part/command.txt"
    echo "== $split_dir $router: started $(date)"
    echo "${cmd[*]}"
    local start=$SECONDS
    if "${cmd[@]}" && [ -f "$part/run.json" ]; then
        echo "== $split_dir $router: done in $((SECONDS - start)) s"
    else
        echo "== $split_dir $router: FAILED after $((SECONDS - start)) s" >&2
        failed+=("$split_dir/$router")
    fi
}

for router in "${ROUTERS[@]}"; do
    run_router template-test "$WORKLOAD/test.jsonl" "$router" --workload "$WORKLOAD"
done

for router in "${ROUTERS[@]}"; do
    run_router paraphrase-test "$PARAPHRASES/test.jsonl" "$router" \
        --workload "$PARAPHRASES" --train-workload "$WORKLOAD" --p2-train dev+paraphrases \
        --p2-model-dir "$RUN/paraphrase-test/models"
done

if [ "${#failed[@]}" -gt 0 ]; then
    echo "Failed: ${failed[*]}. Fix and resubmit; complete routers are skipped." >&2
    exit 1
fi

python -m clinrag.eval.e2e_summary "$RUN/template-test" "$RUN/paraphrase-test" \
    --routers "${ROUTERS[@]}" --out "$RUN/E2E.md"

echo
echo "Accuracy, recall and evidence tokens (the 'all' row of each results.csv):"
for split_dir in template-test paraphrase-test; do
    for router in "${ROUTERS[@]}"; do
        echo "$split_dir: $(head -n 1 "$RUN/$split_dir/parts/$router/results.csv")"
        echo "$split_dir: $(grep "^$router,all," "$RUN/$split_dir/parts/$router/results.csv")"
    done
done

echo "Finished $(date)"
