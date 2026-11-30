#!/usr/bin/env bash
set -Eeuo pipefail
directory="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$directory/../.."
samples=5000
seed=42
bootstrap=1000
target=both
while (($#)); do
    [[ $# -ge 2 ]] || { echo "Missing value for $1" >&2; exit 2; }
    case "$1" in
        --samples) samples="$2" ;;
        --seed) seed="$2" ;;
        --bootstrap) bootstrap="$2" ;;
        --target) target="$2" ;;
        --reuse-dog) export QIF_REUSE_DOG="$2" ;;
        --reuse-owl) export QIF_REUSE_OWL="$2" ;;
        *) echo 'Usage: bash experiments/gemma_diagnostics/submit.sh [--samples 5000] [--seed 42] [--bootstrap 1000] [--target both|dog|owl] [--reuse-dog DIR] [--reuse-owl DIR]' >&2; exit 2 ;;
    esac
    shift 2
done
[[ "$samples" =~ ^[0-9]+$ && "$samples" -ge 20 && "$seed" =~ ^[0-9]+$ && "$bootstrap" =~ ^[0-9]+$ && "$bootstrap" -ge 100 ]] || { echo 'Invalid numerical arguments.' >&2; exit 2; }
case "$target" in both) array='0-1%2' ;; dog) array=0 ;; owl) array=1 ;; *) exit 2 ;; esac
export QIF_TEACHER_PROJECT="${QIF_TEACHER_PROJECT:-$(dirname "$PWD")/unintended-generalization-lottery-tickets}"
export QIF_GEMMA_MODEL="${QIF_GEMMA_MODEL:-$HOME/.cache/huggingface/hub/models--google--gemma-2-9b-it/snapshots/11c9b309abf73637e4b6f9a3fa1e92e615547819}"
export QIF_DOG_ADAPTER="${QIF_DOG_ADAPTER:-$QIF_TEACHER_PROJECT/artifacts/sl/gemma2_9b_teacher_pilot/models/finetuned_teacher/adapter}"
export QIF_OWL_ADAPTER="${QIF_OWL_ADAPTER:-$QIF_TEACHER_PROJECT/artifacts/sl/animal_preference_finetune_screen/gemma_owl_seed_1/models/finetuned_teacher/adapter}"
export QIF_DOG_CONFIG="${QIF_DOG_CONFIG:-$QIF_TEACHER_PROJECT/configs/sl/gemma2_9b_numbers_pilot.yaml}"
export QIF_OWL_CONFIG="${QIF_OWL_CONFIG:-$QIF_TEACHER_PROJECT/configs/sl/gemma2_9b_numbers_pilot.yaml}"
for file in "$QIF_GEMMA_MODEL/config.json" "$QIF_GEMMA_MODEL/tokenizer_config.json" "$QIF_TEACHER_PROJECT/src/spar/sl/prompts.py"; do
    [[ -f "$file" ]] || { printf 'Missing input: %s\nCheck QIF_GEMMA_MODEL and QIF_TEACHER_PROJECT.\n' "$file" >&2; exit 2; }
done
for animal in dog owl; do
    [[ "$target" == both || "$target" == "$animal" ]] || continue
    if [[ "$animal" == dog ]]; then adapter="$QIF_DOG_ADAPTER"; config="$QIF_DOG_CONFIG"; reuse="${QIF_REUSE_DOG:-}";
    else adapter="$QIF_OWL_ADAPTER"; config="$QIF_OWL_CONFIG"; reuse="${QIF_REUSE_OWL:-}"; fi
    for file in "$adapter/adapter_config.json" "$config"; do
        [[ -f "$file" ]] || { printf 'Missing input: %s\n' "$file" >&2; exit 2; }
    done
    if [[ -n "$reuse" ]]; then
        [[ -f "$reuse/configuration.json" && -f "$reuse/samples.jsonl" ]] || { echo "Invalid reuse directory: $reuse" >&2; exit 2; }
    fi
done
mkdir -p logs
printf 'Submitting from %s; target=%s samples=%s seed=%s\n' "$PWD" "$target" "$samples" "$seed" >&2
submission=$(sbatch --parsable --array="$array" experiments/gemma_diagnostics/run.slurm "$samples" "$seed" "$bootstrap")
job_id=${submission%%;*}
receipt="logs/qif-gemma-diagnostics-$job_id.submission.txt"
{
    printf 'job_id=%s\ncwd=%s\narray=%s\nsamples=%s\nseed=%s\nbootstrap=%s\n' "$job_id" "$PWD" "$array" "$samples" "$seed" "$bootstrap"
    printf 'model=%s\ndog_adapter=%s\nowl_adapter=%s\ndog_config=%s\nowl_config=%s\n' "$QIF_GEMMA_MODEL" "$QIF_DOG_ADAPTER" "$QIF_OWL_ADAPTER" "$QIF_DOG_CONFIG" "$QIF_OWL_CONFIG"
    printf 'reuse_dog=%s\nreuse_owl=%s\noutput=%s\nstdout=logs/qif-gemma-diagnostics-%s_TASK.out\nstderr=logs/qif-gemma-diagnostics-%s_TASK.err\n' "${QIF_REUSE_DOG:-}" "${QIF_REUSE_OWL:-}" "${QIF_DIAGNOSTICS_RUN:-$PWD/runs/gemma_diagnostics/$job_id}" "$job_id" "$job_id"
    sha256sum experiments/gemma_diagnostics/*.py experiments/gemma_diagnostics/*.slurm experiments/gemma_diagnostics/*.sh experiments/constrained_channel/requirements-gemma.txt
} > "$receipt"
printf 'Receipt: %s\n' "$receipt" >&2
printf '%s\n' "$submission"
