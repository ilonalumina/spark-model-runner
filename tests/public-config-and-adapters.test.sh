#!/usr/bin/env bash
set -uo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
work="$(mktemp -d)"; trap 'rm -rf "$work"' EXIT
fail=0; pass=0
ok() { pass=$((pass + 1)); }
bad() { fail=$((fail + 1)); echo "FAIL: $*"; }

mkdir -p "$work/bin" "$work/state" "$work/exl3" "$work/mimo" "$work/mimo-model/audio_tokenizer"

if env -i PATH="$PATH" bash -c 'set -euo pipefail; set -a; . "$1"; set +a' _ "$here/config.example"; then
    ok
else
    bad "config.example sources cleanly under set -euo pipefail"
fi

cat >"$work/state/config" <"$here/config.example"
if MODEL_RUNNER_BASE="$here" MODEL_RUNNER_STATE="$work/state" bash -c '
    set -euo pipefail
    BASE="$MODEL_RUNNER_BASE"
    CONFIG="$MODEL_RUNNER_STATE/config"
    NAME=model-runner
    eval "$(sed -n "/^log()/,/^load_launched()/p" "$BASE/model-runner" | sed "\$d")"
    ADAPTER_TOPOLOGY=pair
    if require_worker_config test-pair >/dev/null 2>&1; then exit 1; fi
    ADAPTER_TOPOLOGY=single
    require_worker_config test-single >/dev/null 2>&1
    ADAPTER_TOPOLOGY=pair
    HEAD_IP="<head-link-ip>" WORKER_IP="192.0.2.2" WORKER_SSH="ops@192.0.2.2"
    if require_worker_config test-placeholder >/dev/null 2>&1; then exit 1; fi
    HEAD_IP="192.0.2.1" WORKER_IP="192.0.2.2" WORKER_SSH="ops@192.0.2.2"
    require_worker_config test-valid >/dev/null 2>&1
'; then
    ok
else
    bad "model-runner require_worker_config handles empty, placeholder, single, and valid configs"
fi

cat >"$work/exl3/start.sh" <<'STUB'
#!/usr/bin/env bash
printf 'HEAD_IP=%s WORKER_IP=%s WORKER_SSH=%s\n' "${HEAD_IP:-}" "${WORKER_IP:-}" "${WORKER_SSH:-}" > "$EXL3_OUT"
STUB
chmod +x "$work/exl3/start.sh"
printf 'PORT=8888\n' >"$work/exl3/.env"

(
    RECIPE_DIR="$work/exl3"
    HEAD_IF=eth9 WORKER_IF=eth9 HEAD_IB=mlx_a WORKER_IB=mlx_b HEAD_GIDX=3 WORKER_GIDX=3
    # shellcheck disable=SC1090
    source "$here/adapters/DeepSeek-V4.1-Flash/DeepSeek-v4.1-Flash-EXL3-2x-DGX-Sparks.sh"

    HEAD_IP="" WORKER_IP="" WORKER_SSH=""
    if adapter_prepare 2>/dev/null; then exit 11; fi
    HEAD_IP="<head-ip>" WORKER_IP="192.0.2.2" WORKER_SSH="ops@192.0.2.2"
    if adapter_prepare 2>/dev/null; then exit 12; fi

    HEAD_IP="192.0.2.1" WORKER_IP="192.0.2.2" WORKER_SSH="ops@192.0.2.2"
    adapter_prepare 2>/dev/null || exit 13
    EXL3_OUT="$work/exl3.out" adapter_start 2>/dev/null || exit 14
    [ "$(cat "$work/exl3.out")" = "HEAD_IP=192.0.2.1 WORKER_IP=192.0.2.2 WORKER_SSH=ops@192.0.2.2" ] || exit 15

    printf 'PORT=8888\nHEAD_IP=\n' >"$work/exl3/.env"
    if adapter_prepare 2>/dev/null; then exit 16; fi

    printf 'PORT=8888\nWORKER_IP=198.51.100.2\n' >"$work/exl3/.env"
    if adapter_prepare 2>/dev/null; then exit 17; fi
) && ok || bad "DeepSeek EXL3 adapter config validation and non-default address export (rc $?)"

touch "$work/mimo-key"
for f in config.json model.safetensors.index.json preprocessor_config.json audio_tokenizer/model.safetensors model_mtp.safetensors; do
    printf 'x' >"$work/mimo-model/$f"
done
printf 'x' >"$work/mimo-model/model_pp0_ep0_shard0.safetensors"

cat >"$work/mimo/start.sh" <<'STUB'
#!/usr/bin/env bash
printf 'HEAD_IP=%s WORKER_IPS=%s NFS_CLIENTS=%s\n' "${HEAD_IP:-}" "${WORKER_IPS:-}" "${NFS_CLIENTS:-}" > "$MIMO_OUT"
STUB
chmod +x "$work/mimo/start.sh"

cat >"$work/bin/docker" <<'STUB'
#!/usr/bin/env bash
echo "base:test"
STUB
cat >"$work/bin/rpcinfo" <<'STUB'
#!/usr/bin/env bash
exit 0
STUB
cat >"$work/bin/nvidia-smi" <<'STUB'
#!/usr/bin/env bash
exit 0
STUB
cat >"$work/bin/python3" <<'STUB'
#!/usr/bin/env bash
case "$*" in
    *"import pexpect"*) exit 0 ;;
    *) exec /usr/bin/python3 "$@" ;;
esac
STUB
chmod +x "$work/bin/docker" "$work/bin/rpcinfo" "$work/bin/nvidia-smi" "$work/bin/python3"

write_mimo_env() {
    cat >"$work/mimo/.env" <<CFG
MODEL_DIR=$work/mimo-model
EXPECTED_SHARDS=1
BASE_IMAGE=base:test
IMAGE=mimo:test
SSH_IDENTITY=$work/mimo-key
WORKER_DIR=/home/ops/mimo26
WORKER_SSD_DIR=/home/ops/mimo26/ssd
IB_HCA=mlx_a,mlx_b
$1
CFG
}

(
    export PATH="$work/bin:$PATH"
    RECIPE_DIR="$work/mimo"
    HEAD_IF=eth9 WORKER_IF=eth9 HEAD_IB=mlx_a WORKER_IB=mlx_b
    ssh_bounded() { echo "base:test"; }
    # shellcheck disable=SC1090
    source "$here/adapters/MiMo-V2.6-Flash/MiMo-V2.6-Flash-2x-DGX-Sparks.sh"
    _settle_head() { return 0; }

    write_mimo_env ""
    HEAD_IP="" WORKER_IP="" WORKER_SSH=""
    if adapter_prepare 2>/dev/null; then exit 21; fi

    HEAD_IP="192.0.2.1" WORKER_IP="192.0.2.2" WORKER_SSH="ops@192.0.2.2"
    adapter_prepare 2>/dev/null || exit 22
    MIMO_OUT="$work/mimo-default.out" adapter_start 2>/dev/null || exit 23
    [ "$(cat "$work/mimo-default.out")" = "HEAD_IP=192.0.2.1 WORKER_IPS=192.0.2.2 NFS_CLIENTS=192.0.2.2" ] || exit 24

    write_mimo_env 'NFS_CLIENTS=192.0.2.2,192.0.2.9'
    adapter_prepare 2>/dev/null || exit 25
    MIMO_OUT="$work/mimo-override.out" adapter_start 2>/dev/null || exit 26
    [ "$(cat "$work/mimo-override.out")" = "HEAD_IP=192.0.2.1 WORKER_IPS=192.0.2.2 NFS_CLIENTS=192.0.2.2,192.0.2.9" ] || exit 27

    write_mimo_env 'NFS_CLIENTS=198.51.100.9'
    if adapter_prepare 2>/dev/null; then exit 28; fi
    if adapter_start 2>/dev/null; then exit 29; fi

    write_mimo_env 'NFS_CLIENTS='
    if adapter_prepare 2>/dev/null; then exit 30; fi
    if adapter_start 2>/dev/null; then exit 31; fi

    write_mimo_env 'HEAD_IP='
    if adapter_prepare 2>/dev/null; then exit 32; fi
) && ok || bad "MiMo adapter config, NFS_CLIENTS scoping, override, and membership checks (rc $?)"

echo "passed $pass, failed $fail"
[ "$fail" = 0 ]
