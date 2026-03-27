#!/bin/bash
#SBATCH --partition=gpuA100x8
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH -A bcvd-delta-gpu
#SBATCH -t 2:00:00
#SBATCH -J alpaca_gen
#SBATCH -o alpaca_gen_%j.out
#SBATCH -e alpaca_gen_%j.err

set +u
source /etc/bashrc 2>/dev/null || true
source ~/.bashrc
set -ueo pipefail

conda activate alpaca_eval

export HF_HOME="${HF_HOME:-/projects/bcvd/ldasu/.hf_cache}"
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
CONFIG="${CONFIG:-Mistral-7B-Instruct-SimPO}"
SIMPO_DIR="${SIMPO_DIR:-/u/ldasu/SimPO}"
EVAL_DIR="${SIMPO_DIR}/eval/alpacaeval2"
OUTPUT_BASE="${OUTPUT_BASE:-${EVAL_DIR}/results}"
OUTPUT_PATH="${OUTPUT_BASE}/${CONFIG}"

mkdir -p "${OUTPUT_PATH}"

# Move SLURM logs into the model's results folder so they're easy to find
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  mv -f "alpaca_gen_${SLURM_JOB_ID}.out" "${OUTPUT_PATH}/gen_${SLURM_JOB_ID}.out" 2>/dev/null || true
  mv -f "alpaca_gen_${SLURM_JOB_ID}.err" "${OUTPUT_PATH}/gen_${SLURM_JOB_ID}.err" 2>/dev/null || true
fi

# Clear cached outputs to force fresh generation
if [[ -f "${OUTPUT_PATH}/model_outputs.json" ]]; then
  echo "Removing cached model_outputs.json to force fresh generation"
  rm -f "${OUTPUT_PATH}/model_outputs.json"
fi

# Resolve relative template paths in the config
TMP_CONFIG=$(mktemp /tmp/alpaca_cfg_XXXX.yaml)
sed "s|prompt_template: templates/|prompt_template: ${EVAL_DIR}/templates/|g" \
  "${EVAL_DIR}/configs/${CONFIG}.yaml" > "${TMP_CONFIG}"

echo "CONFIG:      ${CONFIG}"
echo "OUTPUT_PATH: ${OUTPUT_PATH}"
echo "TMP_CONFIG:  ${TMP_CONFIG}"

# Run generation only — patch alpaca_eval.main.evaluate to a no-op so
# evaluate_from_model exits after saving model_outputs.json
python - "${TMP_CONFIG}" "${OUTPUT_PATH}" << 'PYEOF'
import sys, json
from pathlib import Path
import alpaca_eval.main as m

config_path = sys.argv[1]
output_path = sys.argv[2]

# Patch out the annotation step
m.evaluate = lambda *a, **kw: print("INFO: annotation skipped (generate-only mode)")

m.evaluate_from_model(
    model_configs=config_path,
    output_path=output_path,
)

out = Path(output_path)
if (out / "model_outputs.json").exists():
    import json as _j
    n = len(_j.loads((out / "model_outputs.json").read_text()))
    print(f"DONE: {n} outputs saved to {out}/model_outputs.json")
else:
    print("WARNING: model_outputs.json not found — check logs above")
    sys.exit(1)
PYEOF

rm -f "${TMP_CONFIG}"

