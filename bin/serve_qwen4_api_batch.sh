#!/usr/bin/env bash
# HyperStrata: High-concurrency (c=1..64) OpenAI /v1 server for Qwen4-35B-A3B on 32 GB Blackwell (SM120a).
# Powered by -DSTRATA_WINDOW_MAX_T=64 (build-batch64/strata):
#   MODE=plain   BATCH=32 ./bin/serve_qwen4_api_batch.sh  # default: 1,084.4 tok/s @ c=32 (0.97s p50 TTFT, 26.63 GiB VRAM)
#   MODE=plain   BATCH=64 ./bin/serve_qwen4_api_batch.sh  # 1,102.9 tok/s @ c=64 (16x SGLang 32GB c=4 cap, 29.29 GiB VRAM)
#   MODE=dflash2 BATCH=16 ./bin/serve_qwen4_api_batch.sh  # mixed c=1..32 server (469-502 tok/s @ c=1 + 853.1 tok/s @ c=32)
set -euo pipefail

HYPERSTRATA_ROOT="${HYPERSTRATA_ROOT:-/opt/hyperstrata}"
PORT="${PORT:-8002}"
HOST="${HOST:-0.0.0.0}"
MODE="${MODE:-plain}"
BATCH="${BATCH:-32}"
MAX_CTX="${MAX_CTX:-65536}"
if [[ "${BATCH}" -ge 64 ]]; then
  KV_FMT="${KV_FMT:-q4_0}"
  export STRATA_KV_NVFP4="${STRATA_KV_NVFP4:-1}"
else
  KV_FMT="${KV_FMT:-int8}"
fi
VOCAB="${VOCAB:-${HYPERSTRATA_ROOT}/models/dflash2/draft_vocab_qwen4_96k.bin}"
DF2_PACK="${DF2_PACK:-${HYPERSTRATA_ROOT}/models/dflash2/qwen4-35b-a3b-dflash2.nvfp4-mlp-selq4.pack}"
EXE="${EXE:-${HYPERSTRATA_ROOT}/engine/build-batch64/strata}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

export PYTHONPATH="${HYPERSTRATA_ROOT}/engine/terminal${PYTHONPATH:+:${PYTHONPATH}}"
export STRATA_ENGINE_NICE="${STRATA_ENGINE_NICE:-0}"

CFG_FILE="$(mktemp /tmp/hyperstrata_batch_cfg.XXXXXX.json)"
trap 'rm -f "${CFG_FILE}"' EXIT

if [[ "${MODE}" == "plain" ]]; then
  export STRATA_NVFP4_DEC_SM120="${STRATA_NVFP4_DEC_SM120:-w4a4}"
  cat > "${CFG_FILE}" <<EOF
{
  "exe": "${EXE}",
  "model_name": "qwen4-35b-a3b-nvfp4-q6dense",
  "drafting": "off",
  "parallel": ${BATCH},
  "args": [
    "--pack", "${HYPERSTRATA_ROOT}/models/packs/nvfp4_q6dense_sm12/pack",
    "--native", "${HYPERSTRATA_ROOT}/models/packs/nvfp4_q6dense/qwen4-35b-a3b-nvfp4-q6dense.gguf",
    "--ple-gguf", "${HYPERSTRATA_ROOT}/models/packs/ple-fp8.gguf",
    "--ple-io", "ram",
    "--embd-gguf", "${HYPERSTRATA_ROOT}/models/packs/token-embd-bf16.gguf",
    "--expert-cache", "10240",
    "--prefill", "auto",
    "--max-context", "${MAX_CTX}",
    "--kv", "${KV_FMT}",
    "--rope-scaling", "none",
    "--batch", "${BATCH}",
    "--spec", "0",
    "--suffix-draft", "0",
    "--lookup-chain", "0"
  ]
}
EOF
else
  export STRATA_NVFP4_DEC_SM120="${STRATA_NVFP4_DEC_SM120:-w4a4}"
  export STRATA_BATCH_DF2_CONF="${STRATA_BATCH_DF2_CONF:-0}"
  if [[ "${BATCH}" -ge 16 ]]; then
    export STRATA_BATCH_WIN_CAP="${STRATA_BATCH_WIN_CAP:-16}"
  fi
  cat > "${CFG_FILE}" <<EOF
{
  "exe": "${EXE}",
  "model_name": "qwen4-35b-a3b-nvfp4-q6dense",
  "drafting": "dflash2",
  "parallel": ${BATCH},
  "args": [
    "--pack", "${HYPERSTRATA_ROOT}/models/packs/nvfp4_q6dense_sm12/pack",
    "--native", "${HYPERSTRATA_ROOT}/models/packs/nvfp4_q6dense/qwen4-35b-a3b-nvfp4-q6dense.gguf",
    "--ple-gguf", "${HYPERSTRATA_ROOT}/models/packs/ple-fp8.gguf",
    "--ple-io", "ram",
    "--embd-gguf", "${HYPERSTRATA_ROOT}/models/packs/token-embd-bf16.gguf",
    "--expert-cache", "10240",
    "--prefill", "auto",
    "--max-context", "${MAX_CTX}",
    "--kv", "${KV_FMT}",
    "--rope-scaling", "none",
    "--batch", "${BATCH}",
    "--draft", "dflash2",
    "--draft-model", "${DF2_PACK}",
    "--draft-fallback", "none",
    "--mtp-draft-vocab", "${VOCAB}",
    "--spec", "8",
    "--draft-conf", "0.0",
    "--suffix-draft", "0",
    "--lookup-chain", "0"
  ]
}
EOF
fi

exec "${PYTHON_BIN}" -m serve.server \
  --engine strata \
  --config "${CFG_FILE}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --no-api-key
