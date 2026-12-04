#!/usr/bin/env bash
# HyperStrata: Single-stream (c=1) peak-speed OpenAI /v1 server for Qwen4-35B-A3B on 32 GB Blackwell (SM120a).
# Usage:
#   PORT=8000 DENSE=q4k ./bin/serve_qwen4_turbo.sh  # default champion: Q4_K+Q6_K_KV dense + 96K vocab + PDL=1 (693.1 tok/s mean, 928.6 math)
#   PORT=8000 DENSE=q6  ./bin/serve_qwen4_turbo.sh  # Q6_K dense + 96K vocab + PDL=1 (660.1 tok/s mean, 923.5 math)
#   PORT=8000 DENSE=q8  ./bin/serve_qwen4_turbo.sh  # Q8_0 dense (17.0K tok/s 8K prefill, 460.3 tok/s 8K->1K E2E)
set -euo pipefail

HYPERSTRATA_ROOT="${HYPERSTRATA_ROOT:-/opt/hyperstrata}"
PORT="${PORT:-8000}"
HOST="${HOST:-0.0.0.0}"
DENSE="${DENSE:-auto}"
MAX_CTX="${MAX_CTX:-32768}"
KV_FMT="${KV_FMT:-int8}"
VOCAB="${VOCAB:-${HYPERSTRATA_ROOT}/models/dflash2/draft_vocab_qwen4_96k.bin}"
DF2_PACK="${DF2_PACK:-${HYPERSTRATA_ROOT}/models/dflash2/qwen4-35b-a3b-dflash2.nvfp4-mlp-selq4.pack}"
EXE="${EXE:-${HYPERSTRATA_ROOT}/engine/build-master/strata}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [[ "${DENSE}" == "auto" ]]; then
  if [[ -d "${HYPERSTRATA_ROOT}/models/packs/nvfp4_q4kdense_sm12/pack" ]]; then
    DENSE="q4k"
  else
    DENSE="q6"
  fi
fi

if [[ "${DENSE}" == "q8" ]]; then
  PACK_DIR="${HYPERSTRATA_ROOT}/models/packs/nvfp4_q8dense_sm12/pack"
  NATIVE_GGUF="${HYPERSTRATA_ROOT}/models/packs/nvfp4_q8dense/qwen4-35b-a3b-nvfp4-q8dense.gguf"
  DRAFT_CONF="${DRAFT_CONF:-0.20}"
  export STRATA_DF2_OPT_WINDOW="${STRATA_DF2_OPT_WINDOW:-0}"
elif [[ "${DENSE}" == "q6" ]]; then
  PACK_DIR="${HYPERSTRATA_ROOT}/models/packs/nvfp4_q6dense_sm12/pack"
  NATIVE_GGUF="${HYPERSTRATA_ROOT}/models/packs/nvfp4_q6dense/qwen4-35b-a3b-nvfp4-q6dense.gguf"
  DRAFT_CONF="${DRAFT_CONF:-0.0}"
  export STRATA_DF2_OPT_WINDOW="${STRATA_DF2_OPT_WINDOW:-1}"
else
  PACK_DIR="${HYPERSTRATA_ROOT}/models/packs/nvfp4_q4kdense_sm12/pack"
  NATIVE_GGUF="${HYPERSTRATA_ROOT}/models/packs/nvfp4_q4kdense/qwen4-35b-a3b-nvfp4-q4kdense.gguf"
  DRAFT_CONF="${DRAFT_CONF:-0.0}"
  export STRATA_DF2_OPT_WINDOW="${STRATA_DF2_OPT_WINDOW:-1}"
fi

export PYTHONPATH="${HYPERSTRATA_ROOT}/engine/terminal${PYTHONPATH:+:${PYTHONPATH}}"
export STRATA_NVFP4_DEC_SM120="${STRATA_NVFP4_DEC_SM120:-sm12}"
export STRATA_DF_PDL="${STRATA_DF_PDL:-1}"
export STRATA_ENGINE_NICE="${STRATA_ENGINE_NICE:-0}"

CFG_FILE="$(mktemp /tmp/hyperstrata_turbo_cfg.XXXXXX.json)"
trap 'rm -f "${CFG_FILE}"' EXIT

cat > "${CFG_FILE}" <<EOF
{
  "exe": "${EXE}",
  "model_name": "qwen4-35b-a3b-nvfp4-${DENSE}dense",
  "drafting": "dflash2",
  "args": [
    "--pack", "${PACK_DIR}",
    "--native", "${NATIVE_GGUF}",
    "--ple-gguf", "${HYPERSTRATA_ROOT}/models/packs/ple-fp8.gguf",
    "--ple-io", "ram",
    "--embd-gguf", "${HYPERSTRATA_ROOT}/models/packs/token-embd-bf16.gguf",
    "--expert-cache", "10240",
    "--prefill", "auto",
    "--max-context", "${MAX_CTX}",
    "--kv", "${KV_FMT}",
    "--rope-scaling", "none",
    "--draft", "dflash2",
    "--draft-model", "${DF2_PACK}",
    "--draft-fallback", "none",
    "--mtp-draft-vocab", "${VOCAB}",
    "--spec", "8",
    "--draft-conf", "${DRAFT_CONF}",
    "--suffix-draft", "0",
    "--lookup-chain", "0"
  ]
}
EOF

exec "${PYTHON_BIN}" -m serve.server \
  --engine strata \
  --config "${CFG_FILE}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --no-api-key
