#!/usr/bin/env bash
set -Eeuo pipefail
directory="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$directory/../.."
samples="${1:-1000}"
seed="${2:-42}"
[[ $# -le 2 && "$samples" =~ ^[0-9]+$ && "$samples" -ge 20 && "$seed" =~ ^[0-9]+$ ]] || {
    echo 'Usage: bash experiments/gemma_owl/submit.sh [samples>=20] [MC-seed]' >&2
    exit 2
}
project="${QIF_TEACHER_PROJECT:-$(dirname "$PWD")/unintended-generalization-lottery-tickets}"
export QIF_TEACHER_PROJECT="$project"
export QIF_OWL_ADAPTER="${QIF_OWL_ADAPTER:-$project/artifacts/sl/animal_preference_finetune_screen/gemma_owl_seed_1/models/finetuned_teacher/adapter}"
export QIF_OWL_CONFIG="${QIF_OWL_CONFIG:-$project/configs/sl/gemma2_9b_numbers_pilot.yaml}"
export QIF_GEMMA_MODEL="${QIF_GEMMA_MODEL:-$HOME/.cache/huggingface/hub/models--google--gemma-2-9b-it/snapshots/11c9b309abf73637e4b6f9a3fa1e92e615547819}"
for file in "$QIF_OWL_ADAPTER/adapter_config.json" "$QIF_OWL_CONFIG" "$QIF_GEMMA_MODEL/config.json" "$QIF_GEMMA_MODEL/tokenizer_config.json" "$project/src/spar/sl/prompts.py"; do
    [[ -f "$file" ]] || { printf 'Missing input: %s\nCheck QIF_GEMMA_MODEL, QIF_OWL_CONFIG, QIF_OWL_ADAPTER and QIF_TEACHER_PROJECT.\n' "$file" >&2; exit 2; }
done
mkdir -p logs
printf 'Submitting from %s\nadapter=%s\nconfig=%s\n' "$PWD" "$QIF_OWL_ADAPTER" "$QIF_OWL_CONFIG" >&2
submission=$(sbatch --parsable experiments/gemma_owl/run.slurm "$samples" "$seed")
job_id=${submission%%;*}
printf 'job=%s\ncwd=%s\nmodel=%s\nadapter=%s\nconfig=%s\nsamples=%s\nseed=%s\noutput=%s\nstdout=logs/qif-gemma-owl-%s.out\nstderr=logs/qif-gemma-owl-%s.err\n' \
    "$job_id" "$PWD" "$QIF_GEMMA_MODEL" "$QIF_OWL_ADAPTER" "$QIF_OWL_CONFIG" "$samples" "$seed" \
    "${QIF_OWL_AUDIT_RUN:-$PWD/runs/gemma_owl_audit/$job_id}" "$job_id" "$job_id" > "logs/qif-gemma-owl-$job_id.submission.txt"
printf '%s\n' "$submission"
