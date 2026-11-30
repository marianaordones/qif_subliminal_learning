#!/usr/bin/env bash
#SBATCH --job-name=qif-gemma-diag
#SBATCH --partition=high_performance
#SBATCH --qos=high
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:L40S:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --array=0-1%2
#SBATCH --output=logs/qif-gemma-diagnostics-%A_%a.out
#SBATCH --error=logs/qif-gemma-diagnostics-%A_%a.err
#SBATCH --open-mode=append

set -Eeuo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the qif repository root}"
samples="${1:-5000}"
seed="${2:-42}"
bootstrap="${3:-1000}"
[[ "$samples" =~ ^[0-9]+$ && "$samples" -ge 20 && "$seed" =~ ^[0-9]+$ && "$bootstrap" =~ ^[0-9]+$ && "$bootstrap" -ge 100 ]] || exit 2
case "$SLURM_ARRAY_TASK_ID" in
    0) target=dog; adapter="${QIF_DOG_ADAPTER:?Use submit.sh}"; config="${QIF_DOG_CONFIG:?Use submit.sh}"; reuse="${QIF_REUSE_DOG:-}" ;;
    1) target=owl; adapter="${QIF_OWL_ADAPTER:?Use submit.sh}"; config="${QIF_OWL_CONFIG:?Use submit.sh}"; reuse="${QIF_REUSE_OWL:-}" ;;
    *) exit 2 ;;
esac
project="${QIF_TEACHER_PROJECT:?Use submit.sh}"
model="${QIF_GEMMA_MODEL:?Use submit.sh}"
output="${QIF_DIAGNOSTICS_RUN:-$PWD/runs/gemma_diagnostics/$SLURM_ARRAY_JOB_ID}/$target"
printf 'job=%s task=%s target=%s node=%s cwd=%s output=%s CUDA_VISIBLE_DEVICES=%s\n' "$SLURM_ARRAY_JOB_ID" "$SLURM_ARRAY_TASK_ID" "$target" "$(hostname)" "$PWD" "$output" "${CUDA_VISIBLE_DEVICES:-unset}"
printf 'model=%s\nadapter=%s\nconfig=%s\nreuse=%s\n' "$model" "$adapter" "$config" "$reuse"
for file in "$model/config.json" "$model/tokenizer_config.json" "$adapter/adapter_config.json" "$config" "$project/src/spar/sl/prompts.py"; do
    [[ -f "$file" ]] || { printf 'Missing input: %s\n' "$file" >&2; exit 2; }
done
[[ -f "$adapter/adapter_model.safetensors" || -f "$adapter/adapter_model.bin" ]] || { echo 'Missing adapter weights' >&2; exit 2; }
nvidia-smi
mkdir -p "$output"
exec 8>"$output/.job.lock"
flock -n 8
scratch="$(mktemp -d "${CLUSTER_BUILD_TMP:-${SLURM_TMPDIR:-/tmp}}/qif-gemma-diag.XXXXXXXX")"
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
assert (torch.ones(16, device='cuda') * 2).sum().item() == 32
print(f'CUDA smoke test passed; GPU={torch.cuda.get_device_name(0)}', flush=True)
PY
extra=()
if [[ -n "$reuse" ]]; then extra+=(--reuse-dir "$reuse"); fi
"$qif_python" -S -m experiments.gemma_diagnostics.run \
    --project "$project" --model "$model" --adapter "$adapter" --config "$config" \
    --target "$target" --output "$output" --samples "$samples" --seed "$seed" \
    --bootstrap "$bootstrap" "${extra[@]}"
# Plotting uses the existing dedicated runtime; GPU tensors were released above.
qif_init_runtime plot
"$qif_python" -S -m experiments.gemma_diagnostics.plot --run "$output"
