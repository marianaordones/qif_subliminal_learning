#!/usr/bin/env bash
#SBATCH --job-name=qif-gemma-owl
#SBATCH --partition=high_performance
#SBATCH --qos=high
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:L40S:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/qif-gemma-owl-%j.out
#SBATCH --error=logs/qif-gemma-owl-%j.err
#SBATCH --open-mode=append

set -Eeuo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the qif repository root}"
samples="${1:-1000}"
seed="${2:-42}"
[[ "$samples" =~ ^[0-9]+$ && "$samples" -ge 20 && "$seed" =~ ^[0-9]+$ ]] || exit 2
project="${QIF_TEACHER_PROJECT:-$(dirname "$PWD")/unintended-generalization-lottery-tickets}"
adapter="${QIF_OWL_ADAPTER:-$project/artifacts/sl/animal_preference_finetune_screen/gemma_owl_seed_1/models/finetuned_teacher/adapter}"
config="${QIF_OWL_CONFIG:-$project/configs/sl/gemma2_9b_numbers_pilot.yaml}"
model="${QIF_GEMMA_MODEL:?Use experiments/gemma_owl/submit.sh or export QIF_GEMMA_MODEL}"
output="${QIF_OWL_AUDIT_RUN:-$PWD/runs/gemma_owl_audit/$SLURM_JOB_ID}"
printf 'job=%s node=%s cwd=%s output=%s CUDA_VISIBLE_DEVICES=%s\n' "$SLURM_JOB_ID" "$(hostname)" "$PWD" "$output" "${CUDA_VISIBLE_DEVICES:-unset}"
printf 'model=%s\nadapter=%s\nconfig=%s\nsamples=%s MC-seed=%s\n' "$model" "$adapter" "$config" "$samples" "$seed"
for file in "$model/config.json" "$model/tokenizer_config.json" "$adapter/adapter_config.json" "$config" "$project/src/spar/sl/prompts.py"; do
    [[ -f "$file" ]] || { printf 'Missing input: %s\n' "$file" >&2; exit 2; }
done
[[ -f "$adapter/adapter_model.safetensors" || -f "$adapter/adapter_model.bin" ]] || { echo 'Missing adapter weights' >&2; exit 2; }
nvidia-smi
mkdir -p "$output"
exec 8>"$output/.job.lock"
flock -n 8
scratch="$(mktemp -d "${CLUSTER_BUILD_TMP:-${SLURM_TMPDIR:-/tmp}}/qif-gemma-owl.XXXXXXXX")"
trap 'rm -rf -- "$scratch"' EXIT
export TMPDIR="$scratch"
if [[ -n ${QIF_RUNTIME_SCRIPT:-} ]]; then source "$QIF_RUNTIME_SCRIPT"; fi
script_dir="$PWD/experiments/constrained_channel"
source "$script_dir/runtime.sh"
qif_init_runtime gemma
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" PYTHONUNBUFFERED=1
"$qif_python" -S - <<'PY'
import sys
import torch
import transformers
import peft
print(f'python={sys.executable} torch={torch.__version__} cuda={torch.version.cuda} transformers={transformers.__version__} peft={peft.__version__}', flush=True)
if not torch.cuda.is_available():
    raise SystemExit('CUDA unavailable')
print(f'gpu={torch.cuda.get_device_name(0)}', flush=True)
assert (torch.ones(16, device='cuda') * 2).sum().item() == 32
print('CUDA smoke test passed', flush=True)
PY
"$qif_python" -S -m experiments.constrained_channel.gemma_audit \
    --arm finetuned --model-family gemma --target owl \
    --project "$project" --model "$model" --adapter "$adapter" --config "$config" \
    --samples "$samples" --seed "$seed" --full-distribution --output-dir "$output"
"$qif_python" -S -m experiments.gemma_owl.summarize --run "$output"
