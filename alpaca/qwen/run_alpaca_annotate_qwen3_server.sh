#!/bin/bash
#SBATCH --partition=gpuA100x8
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH -A bcvd-delta-gpu
#SBATCH -t 12:00:00
#SBATCH -J alpaca_qwen3_srv
#SBATCH -o /u/ldasu/SimPO/alpacaEval/qwen3.5-9B/alpaca_qwen3_srv_%j.out
#SBATCH -e /u/ldasu/SimPO/alpacaEval/qwen3.5-9B/alpaca_qwen3_srv_%j.err

set +u
export BASHRCSOURCED=${BASHRCSOURCED:-0}
source /etc/bashrc
source ~/.bashrc
set -ueo pipefail

conda activate alpaca_eval

export HF_HOME=/projects/bcvd/ldasu/.hf_cache
unset TRANSFORMERS_CACHE
export OPENAI_API_KEY=EMPTY
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
export NO_PROXY=127.0.0.1,localhost
export no_proxy=127.0.0.1,localhost

CONFIG="${CONFIG:-Mistral-7B-Instruct-SimPO}"
SIMPO_DIR="${SIMPO_DIR:-/u/ldasu/SimPO}"
EVAL_DIR="${SIMPO_DIR}/eval/alpacaeval2"
ANNOTATOR_DIR="${EVAL_DIR}/annotators/qwen3_server"
OUT_SUFFIX="${OUT_SUFFIX:-qwen3srv}"
OUTPUT_PATH="${EVAL_DIR}/results/${CONFIG}-${OUT_SUFFIX}"
GEN_BASE="${GEN_BASE:-/u/ldasu/SimPO/alpacaEval}"

mkdir -p "${OUTPUT_PATH}"

cp -f "${GEN_BASE}/${CONFIG}/model_outputs.json" "${OUTPUT_PATH}/"
cp -f "${GEN_BASE}/${CONFIG}/reference_outputs.json" "${OUTPUT_PATH}/" || true

cleanup() {
  [[ -n "${VLLM_PID:-}" ]] && kill "${VLLM_PID}" || true
}
trap cleanup EXIT

python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen3.5-9B \
  --dtype bfloat16 \
  --tensor-parallel-size 1 \
  --max-model-len 4096 \
  --enforce-eager \
  --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --port 8000 > "${OUTPUT_PATH}/vllm_server.log" 2>&1 &
VLLM_PID=$!

sleep 8

READY=0
for i in {1..180}; do
  if python - <<'PY'
import sys, urllib.request
for u in ["http://127.0.0.1:8000/health", "http://127.0.0.1:8000/v1/models"]:
    try:
        with urllib.request.urlopen(u, timeout=2) as r:
            if r.status == 200:
                sys.exit(0)
    except Exception:
        pass
sys.exit(1)
PY
  then
    READY=1
    break
  fi
  sleep 2
done

if [[ "${READY}" -ne 1 ]]; then
  tail -n 200 "${OUTPUT_PATH}/vllm_server.log" || true
  exit 1
fi

cd "${EVAL_DIR}"
alpaca_eval evaluate \
  --model_outputs "${OUTPUT_PATH}/model_outputs.json" \
  --output_path "${OUTPUT_PATH}" \
  --annotators_config "${ANNOTATOR_DIR}"
