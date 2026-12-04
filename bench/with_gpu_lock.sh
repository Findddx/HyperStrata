#!/usr/bin/env bash
# Single-GPU mutual exclusion wrapper for RTX 5090 D (rtx5090-testbed).
# Enforces exclusive access via kernel flock on /tmp/gpu5090.lock.
# All diagnostic messages go to stderr so wrapped command stdout is never polluted.
#
# Usage:
#   with_gpu_lock.sh [--timeout SEC] [--nonblock] [--strict-idle] [--quiet] [--tag NAME] [--] <command> [args...]
#
# Environment variables:
#   GPU_LOCK_FILE              Lock file path (default: /tmp/gpu5090.lock)
#   GPU_LOCK_TIMEOUT           Seconds to wait for lock (default: infinite)
#   GPU_LOCK_MAX_IDLE_VRAM_MIB VRAM MiB threshold for dirty-GPU warning/strict check (default: 1500)

set -euo pipefail

LOCK_FILE="${GPU_LOCK_FILE:-/tmp/gpu5090.lock}"
OWNER_FILE="${LOCK_FILE}.owner"
TIMEOUT="${GPU_LOCK_TIMEOUT:-}"
MAX_IDLE_VRAM_MIB="${GPU_LOCK_MAX_IDLE_VRAM_MIB:-1500}"
NONBLOCK=0
STRICT_IDLE=0
QUIET=0
TAG=""

usage() {
    cat >&2 <<'EOF'
Usage: with_gpu_lock.sh [options] [--] <command> [args...]

Options:
  --timeout SEC    Fail with exit code 124 if lock is not acquired within SEC seconds
  --nonblock       Fail immediately with exit code 124 if lock is already held
  --strict-idle    Abort (exit 125) if GPU VRAM usage exceeds GPU_LOCK_MAX_IDLE_VRAM_MIB before launch
  --quiet          Suppress lock/GPU status messages on stderr
  --tag NAME       Human-readable label recorded in lock owner metadata
  -h, --help       Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --timeout)
            [[ $# -ge 2 ]] || { echo "[gpu-lock] ERROR: --timeout requires a value" >&2; exit 2; }
            TIMEOUT="$2"
            shift 2
            ;;
        --nonblock)
            NONBLOCK=1
            shift
            ;;
        --strict-idle)
            STRICT_IDLE=1
            shift
            ;;
        --quiet)
            QUIET=1
            shift
            ;;
        --tag)
            [[ $# -ge 2 ]] || { echo "[gpu-lock] ERROR: --tag requires a value" >&2; exit 2; }
            TAG="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --)
            shift
            break
            ;;
        -*)
            echo "[gpu-lock] ERROR: unknown option: $1 (use -- before command flags)" >&2
            usage
            exit 2
            ;;
        *)
            break
            ;;
    esac
done

if [[ $# -eq 0 ]]; then
    echo "[gpu-lock] ERROR: no command specified" >&2
    usage
    exit 2
fi

log() {
    if [[ "$QUIET" -eq 0 ]]; then
        printf '[gpu-lock] %s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" >&2
    fi
}

# Open lock file without truncating; ensure group/world readable metadata if possible
umask 002
exec 9>>"$LOCK_FILE"

FLOCK_ARGS=()
if [[ "$NONBLOCK" -eq 1 ]]; then
    FLOCK_ARGS+=("-n")
elif [[ -n "$TIMEOUT" ]]; then
    FLOCK_ARGS+=("-w" "$TIMEOUT")
fi

# Non-blocking probe first solely for informative wait logging
if [[ "$NONBLOCK" -eq 0 ]] && ! flock -n 9 2>/dev/null; then
    HOLDER="(unknown)"
    if [[ -r "$OWNER_FILE" ]]; then
        HOLDER="$(tr '\n' ' ' < "$OWNER_FILE" 2>/dev/null || true)"
    fi
    log "WAITING on $LOCK_FILE (current holder: ${HOLDER})"
    if ! flock "${FLOCK_ARGS[@]}" 9; then
        log "TIMEOUT/BUSY waiting for $LOCK_FILE (holder: ${HOLDER})"
        exit 124
    fi
elif [[ "$NONBLOCK" -eq 1 ]]; then
    if ! flock -n 9; then
        HOLDER="(unknown)"
        if [[ -r "$OWNER_FILE" ]]; then
            HOLDER="$(tr '\n' ' ' < "$OWNER_FILE" 2>/dev/null || true)"
        fi
        log "BUSY on $LOCK_FILE (holder: ${HOLDER})"
        exit 124
    fi
fi

T_START_NS="$(date +%s%N)"
CMD_PREVIEW="$*"
printf 'pid=%s user=%s tag=%s acquired_utc=%s cmd=%s\n' \
    "$$" "${USER:-unknown}" "${TAG:-none}" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${CMD_PREVIEW:0:240}" \
    > "$OWNER_FILE" 2>/dev/null || true

cleanup() {
    local rc=$?
    local t_end_ns elapsed_ms gpu_post
    t_end_ns="$(date +%s%N)"
    elapsed_ms="$(( (t_end_ns - T_START_NS) / 1000000 ))"
    gpu_post=""
    if command -v nvidia-smi >/dev/null 2>&1; then
        gpu_post="$(nvidia-smi --query-gpu=memory.used,temperature.gpu,power.draw --format=csv,noheader 2>/dev/null | head -n 1 || true)"
    fi
    rm -f "$OWNER_FILE" 2>/dev/null || true
    log "RELEASED $LOCK_FILE tag=${TAG:-none} rc=${rc} elapsed_ms=${elapsed_ms} gpu_post=[${gpu_post}]"
    # fd 9 closes automatically on process exit, releasing kernel flock
    exit "$rc"
}
trap cleanup EXIT

GPU_PRE=""
VRAM_USED_MIB=""
if command -v nvidia-smi >/dev/null 2>&1; then
    GPU_PRE="$(nvidia-smi --query-gpu=memory.used,memory.total,temperature.gpu,power.draw,clocks.sm --format=csv,noheader 2>/dev/null | head -n 1 || true)"
    VRAM_USED_MIB="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d ' ' || true)"
fi

log "ACQUIRED $LOCK_FILE pid=$$ tag=${TAG:-none} gpu_pre=[${GPU_PRE}]"

if [[ -n "$VRAM_USED_MIB" && "$VRAM_USED_MIB" =~ ^[0-9]+$ ]]; then
    if (( VRAM_USED_MIB > MAX_IDLE_VRAM_MIB )); then
        PROCS="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null | tr '\n' ';' || true)"
        log "WARNING: GPU already using ${VRAM_USED_MIB} MiB (> ${MAX_IDLE_VRAM_MIB} MiB threshold). Active compute apps: ${PROCS:-none}"
        if [[ "$STRICT_IDLE" -eq 1 ]]; then
            log "ABORTING (--strict-idle): GPU is not idle. Stop competing compute processes before benchmarking."
            exit 125
        fi
    fi
fi

# Run wrapped command as child (NOT exec) so EXIT trap logs completion & cleans metadata before releasing lock.
set +e
"$@"
CMD_RC=$?
set -e
exit "$CMD_RC"
