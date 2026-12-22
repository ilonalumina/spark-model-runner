#!/usr/bin/env bash
# Adapter: Ocean's 12 in Docker (Blackwellboy/dsv41-1214-oceans12-be, docker/); docker/oceans12.env wins, so identity, fabric, port and bind keys are verified.

ADAPTER_PORT=""
ADAPTER_MODEL_ID=""
ADAPTER_HEAD_CONTAINER="oceans12-head"
ADAPTER_WORKER_CONTAINER="oceans12-worker"
ADAPTER_READY_TIMEOUT="${ADAPTER_READY_TIMEOUT:-240}"

_O12_SIZE0=105694580736
_O12_SIZE1=105299320832

_config() { echo "$RECIPE_DIR/docker/oceans12.env"; }
_seccomp() { echo "$RECIPE_DIR/docker/seccomp.json"; }

_cfg() {
    env -i bash -c 'set -a; . "$1" >/dev/null 2>&1; printf "%s" "${!2:-}"' _ "$(_config)" "$1"
}

_ssh() { ssh -o BatchMode=yes -o ConnectTimeout=10 "$WORKER_SSH" "$@"; }

_in_list() {
    case ",$2," in *",$1,"*) return 0 ;; esac
    return 1
}

_port() {
    local p
    p="$(_cfg PORT)"
    printf '%s' "${p:-8000}"
}

_API_KEY_FILE_CHECK='
import os, stat, sys
path, shared = sys.argv[1], [os.path.realpath(d) for d in sys.argv[2:] if d]
try:
    if not os.path.isabs(path) or any(c in path for c in ":\r\n,") or os.path.realpath(path) != os.path.normpath(path):
        raise ValueError("path")
    info = os.lstat(path)
    if (not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600
            or info.st_uid not in (os.geteuid(), 0) or not 0 < info.st_size <= 1048576):
        raise ValueError("mode")
    if any(os.path.commonpath([path, d]) == d for d in shared):
        raise ValueError("location")
    with open(path, "rb") as f:
        first = f.readline()
    if b"\x00" in first:
        raise ValueError("binary")
    key = first.decode("utf-8").rstrip("\r\n")
    if key.startswith("DS41_API_KEY="):
        key = key[len("DS41_API_KEY="):]
    if not key.strip():
        raise ValueError("empty")
except (OSError, UnicodeDecodeError, ValueError):
    raise SystemExit("adapter: API_KEY_FILE must be a readable mode-0600 regular file owned by you or root, at an absolute symlink-free path (no commas) outside the checkout and DATA, whose first line holds a non-empty key")
'

_identity_ok() {
    local bad=0 got port bind remote keyfile data
    got="$(_cfg HEAD_IP)"
    [ "$got" = "$HEAD_IP" ] || { echo "adapter: HEAD_IP=$got; this launch's HEAD_IP is $HEAD_IP" >&2; bad=1; }
    got="$(_cfg WORKER_IP)"
    [ "$got" = "$WORKER_IP" ] || { echo "adapter: WORKER_IP=$got; this launch's WORKER_IP is $WORKER_IP" >&2; bad=1; }
    got="$(_cfg HEAD_VERBS)"
    _in_list "$HEAD_IB" "$got" || { echo "adapter: HEAD_VERBS=$got; must list derived head $HEAD_IB" >&2; bad=1; }
    got="$(_cfg WORKER_VERBS)"
    _in_list "$WORKER_IB" "$got" || { echo "adapter: WORKER_VERBS=$got; must list derived worker $WORKER_IB" >&2; bad=1; }
    port="$(_port)"
    if ! [[ "$port" =~ ^[1-9][0-9]*$ ]] || [ "$port" -gt 65535 ]; then
        echo "adapter: PORT=$port is not a valid TCP port in $(_config)" >&2; bad=1
    fi
    [ -n "$(_cfg MODEL_NAME)" ] || { echo "adapter: MODEL_NAME is empty in $(_config)" >&2; bad=1; }
    data="$(_cfg DATA)"
    case "$data" in
        /*) ;;
        *) echo "adapter: DATA must be an absolute path in $(_config)" >&2; bad=1 ;;
    esac
    bind="$(_cfg BIND)"; bind="${bind:-127.0.0.1}"
    remote="$(_cfg REMOTE_BIND)"
    case "$bind" in
        127.0.0.1|localhost) ;;
        0.0.0.0)
            case " $remote " in
                *" --allow-remote-bind "*) ;;
                *) echo "adapter: BIND=0.0.0.0 requires REMOTE_BIND=--allow-remote-bind in $(_config)" >&2; bad=1 ;;
            esac ;;
        *)
            echo "adapter: BIND=$bind is unsupported; use 127.0.0.1, localhost, or 0.0.0.0 so 127.0.0.1:$port health probes succeed" >&2
            bad=1 ;;
    esac
    got="$(_cfg READ_CHUNK)"
    case "$got" in
        ""|2048|4096|8192) ;;
        *) echo "adapter: READ_CHUNK=$got; must be empty, 2048, 4096 or 8192" >&2; bad=1 ;;
    esac
    keyfile="$(_cfg API_KEY_FILE)"
    if [ -n "$keyfile" ]; then
        python3 -c "$_API_KEY_FILE_CHECK" "$keyfile" "$RECIPE_DIR" "$data" || bad=1
    fi
    [ "$bad" = 0 ]
}

_image_ready() {
    local image want fmt h w hr wr
    image="$(_cfg IMAGE)"; image="${image:-oceans12}"
    want="$(_cfg O12_REV)"
    fmt='{"config":{{json .Config}},"layers":{{json .RootFS.Layers}},"os":{{json .Os}},"architecture":{{json .Architecture}},"variant":{{json .Variant}}}'
    if [ -n "$want" ] && [ "$want" != "unknown" ]; then
        hr="$(docker image inspect -f '{{index .Config.Labels "org.oceans12.revision"}}' "$image" 2>/dev/null)" \
            || { echo "adapter: image $image is not on the head" >&2; return 1; }
        wr="$(_ssh "docker image inspect -f '{{index .Config.Labels \"org.oceans12.revision\"}}' '$image'" 2>/dev/null)" \
            || { echo "adapter: image $image is not on the worker" >&2; return 1; }
        [ "$hr" = "$want" ] && [ "$wr" = "$want" ] \
            || { echo "adapter: image revision head ${hr:-?}, worker ${wr:-?}; O12_REV is $want" >&2; return 1; }
    else
        docker image inspect "$image" >/dev/null 2>&1 || { echo "adapter: image $image is not on the head" >&2; return 1; }
        _ssh "docker image inspect '$image' >/dev/null 2>&1" || { echo "adapter: image $image is not on the worker" >&2; return 1; }
    fi
    h="$(docker image inspect -f "$fmt" "$image" | sha256sum)"
    w="$(_ssh "docker image inspect -f $(printf '%q' "$fmt") '$image'" | sha256sum)"
    [ "$h" = "$w" ] || { echo "adapter: image $image differs between the head and the worker (docker save on head, docker load on worker)" >&2; return 1; }
}

_FILES_CHECK='
import os, sys
data, rank, want_size = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
bad = []
pack = os.path.join(data, "pack", f"rank{rank}.ds41j")
try:
    sz = os.path.getsize(pack)
    if sz != want_size:
        bad.append(f"{pack}: {sz} bytes, expected {want_size}")
except OSError as e:
    bad.append(f"{pack}: unreadable ({e})")
if rank == 0:
    for f in ("tokenizer.json", "tokenizer_config.json", "config.json", "generation_config.json"):
        p = os.path.join(data, "pack", f)
        if not os.path.isfile(p) or os.path.getsize(p) == 0:
            bad.append(f"{p} missing or empty")
engram_sizes = []
for f in ("model-00047-of-00048.safetensors", "model-00048-of-00048.safetensors", "engram_aux.safetensors"):
    p = os.path.join(data, "engram", f)
    if not os.path.isfile(p) or os.path.getsize(p) == 0:
        bad.append(f"{p} missing or empty")
    else:
        engram_sizes.append(f"{f} {os.path.getsize(p)}")
if bad:
    print("\n".join(bad), file=sys.stderr)
    sys.exit(1)
print("\n".join(engram_sizes))
'

_files_ready() {
    local data e0 e1
    data="$(_cfg DATA)"
    e0="$(python3 -c "$_FILES_CHECK" "$data" 0 "$_O12_SIZE0")" \
        || { echo "adapter: head files at $data are not complete" >&2; return 1; }
    e1="$(_ssh "python3 -c $(printf '%q' "$_FILES_CHECK") '$data' 1 '$_O12_SIZE1'")" \
        || { echo "adapter: worker files at $data are not complete" >&2; return 1; }
    [ "$e0" = "$e1" ] || { echo "adapter: Engram files at $data/engram differ between head and worker" >&2; return 1; }
}

_pick_read_chunk() {
    local chunk h w m mem='awk "/^MemAvailable/{print int(\$2/1024)}" /proc/meminfo'
    chunk="$(_cfg READ_CHUNK)"
    if [ -n "$chunk" ]; then
        printf '%s\n' "$chunk"
        return 0
    fi
    h="$(awk '/^MemAvailable/{print int($2/1024)}' /proc/meminfo)"
    w="$(_ssh "$mem")" || return 1
    m=$(( h < w ? h : w ))
    chunk=2048
    [ "$m" -lt 117200 ] || chunk=4096
    [ "$m" -lt 119200 ] || chunk=8192
    printf '%s\n' "$chunk"
}

_O12_KEY_WRAPPER='[ -f /run/oceans12/key ] && [ -r /run/oceans12/key ] || { echo "adapter: API key file unreadable" >&2; exit 1; }; [ "$(head -n 1 /run/oceans12/key | wc -c)" -eq "$(head -n 1 /run/oceans12/key | tr -d "\0" | wc -c)" ] || { echo "adapter: API key file contains NUL byte" >&2; exit 1; }; k=""; IFS= read -r k < /run/oceans12/key || [ -n "$k" ]; k="${k%$(printf "\r")}"; k="${k#DS41_API_KEY=}"; [ -n "$(printf "%s" "$k" | tr -d "[:space:]")" ] || { echo "adapter: API key file is empty" >&2; exit 1; }; export DS41_API_KEY="$k"; exec "$@"'

_run_cmd() {
    env -i PATH="$PATH" bash -c '
        set -euo pipefail
        rank=$1 head=$2 worker=$3 chunk=$4
        set -a; . "$5"; set +a
        image="${IMAGE:-oceans12}"
        kv="${KV_TOKENS:-1048576}"
        slots="${MAX_SLOTS:-24}"
        trim_off="${TRIM_OFF:-0}"
        trim_on="${TRIM_ON:-0}"
        min_free="${MIN_FREE_MIB:-1024}"
        ckpt_max="${CKPT_MAX:-160}"
        top_p="${TOP_P:-0.95}"
        top_k="${TOP_K:-20}"
        bind="${BIND:-127.0.0.1}"
        port="${PORT:-8000}"
        model="${MODEL_NAME:-oceans-12}"
        peers="${HEAD_IP}:29620,${WORKER_IP}:29620"
        name=$head; [ "$rank" = 1 ] && name=$worker
        args=(docker run -d --restart no --init --stop-timeout 20 --name "$name"
              --gpus all --ipc=host --network host --device /dev/infiniband
              --ulimit memlock=-1 --cap-add IPC_LOCK
              -v "$DATA:$DATA"
              -e DS41J_PROFILE=0
              -e "DS41_MAX_MODEL_LEN=$kv"
              -e "DS41_KV_TOKENS=$kv"
              -e "DS41J_KV_POOL_TOKENS=$kv"
              -e DS41J_RAM_PREFIX_GIB=0
              -e "DS41_MIN_FREE_MIB=$min_free"
              -e "DS41J_CKPT_MAX=$ckpt_max"
              -e "DS41_MAX_SLOTS=$slots"
              -e "DS41J_ENGRAM_DIR=$DATA/engram"
              -e "DS41J_TRIM_OFF=$trim_off"
              -e "DS41J_TRIM_ON=$trim_on"
              -e "DS41_DEFAULT_TOP_P=$top_p"
              -e "DS41_DEFAULT_TOP_K=$top_k"
              -e "DS41J_PREFILL_CHUNK=$chunk")
        [ -z "$9" ] || args+=(--security-opt "seccomp=$9")
        if [ "$rank" = 0 ] && [ -n "${API_KEY_FILE:-}" ]; then
            python3 -c "$7" "$API_KEY_FILE" "$6" "$DATA"
            args+=(--mount "type=bind,source=$API_KEY_FILE,target=/run/oceans12/key,readonly")
        fi
        args+=("$image")
        if [ "$rank" = 0 ]; then
            if [ -n "${API_KEY_FILE:-}" ]; then
                args+=(sh -ec "$8" _)
            fi
            args+=(/opt/oceans12/ds41-serve --lib /opt/oceans12/libds41j.so
                   --pack "$DATA/pack/rank0.ds41j" --rank 0 --world-size 2
                   --bind "$bind:$port")
            if [ -n "${REMOTE_BIND:-}" ]; then
                read -r -a rflags <<<"$REMOTE_BIND"
                args+=("${rflags[@]}")
            fi
            [ "${VISION:-1}" = 0 ] || args+=(--vision)
            args+=(--max-slots "$slots" --model-name "$model"
                   --tokenizer "$DATA/pack/tokenizer.json"
                   --peers "$peers" --verbs "$HEAD_VERBS")
        else
            args+=(/opt/oceans12/ds41j_worker
                   --pack "$DATA/pack/rank1.ds41j" --rank 1 --world-size 2
                   --peers "$peers" --verbs "$WORKER_VERBS"
                   --kv-tokens "$kv" --max-slots "$slots")
        fi
        printf "%q " "${args[@]}"
    ' _ "$1" "$ADAPTER_HEAD_CONTAINER" "$ADAPTER_WORKER_CONTAINER" "$2" "$(_config)" "$RECIPE_DIR" "$_API_KEY_FILE_CHECK" "$_O12_KEY_WRAPPER" "${3:-}"
}

adapter_prepare() {
    [ -f "$(_config)" ] || { echo "adapter: $(_config) is missing (cp docker/oceans12.env.example docker/oceans12.env)" >&2; return 1; }
    if grep -qE '^[A-Z_]+="?[^"#]*<' "$(_config)"; then
        echo "adapter: $(_config) still has <placeholders>" >&2; return 1
    fi
    if [ -z "${HEAD_IB:-}" ] || [ -z "${WORKER_IB:-}" ]; then
        wait_for_fabric || { echo "adapter: fabric facts not derived (model-runner's wait_for_fabric)" >&2; return 1; }
    fi
    _identity_ok || return 1
    ADAPTER_PORT="$(_port)"
    ADAPTER_MODEL_ID="$(_cfg MODEL_NAME)"
    _image_ready || return 1
    _files_ready || return 1
}

_running() {
    local q="docker inspect -f '{{.State.Running}}' '$1' 2>/dev/null"
    if [ "${2:-}" = w ]; then
        [ "$(_ssh "$q")" = true ]
    else
        [ "$(eval "$q")" = true ]
    fi
}

# Start the head before the worker: the head waits for the worker, while the worker exits if it cannot reach the head.
adapter_start() {
    _identity_ok || return 1
    local port chunk cmd0 cmd1 deadline seccomp="" worker_seccomp="" worker_in=/dev/null
    port="${ADAPTER_PORT:-$(_port)}"
    chunk="$(_pick_read_chunk)" || { echo "adapter: could not determine READ_CHUNK" >&2; return 1; }
    if [ -f "$(_seccomp)" ]; then
        seccomp="$(_seccomp)" worker_seccomp=/dev/stdin worker_in="$seccomp"
    fi
    cmd0="$(_run_cmd 0 "$chunk" "$seccomp")" || { echo "adapter: the rank 0 command could not be built from $(_config)" >&2; return 1; }
    cmd1="$(_run_cmd 1 "$chunk" "$worker_seccomp")" || { echo "adapter: the rank 1 command could not be built from $(_config)" >&2; return 1; }
    eval "$cmd0" >/dev/null || { echo "adapter: rank 0 did not start" >&2; return 1; }
    # sshd may hand the command a socket as stdin, and /dev/stdin cannot be opened on a socket; cat makes it a pipe.
    _ssh "cat | $cmd1" <"$worker_in" >/dev/null || { echo "adapter: rank 1 did not start on the worker" >&2; return 1; }
    deadline=$(( $(date +%s) + ADAPTER_READY_TIMEOUT ))
    until curl -fsS -m 5 -o /dev/null "http://127.0.0.1:${port}/health"; do
        _running "$ADAPTER_HEAD_CONTAINER" || { echo "adapter: rank 0 exited during the load (docker logs $ADAPTER_HEAD_CONTAINER)" >&2; return 1; }
        _running "$ADAPTER_WORKER_CONTAINER" w || { echo "adapter: rank 1 exited during the load (docker logs $ADAPTER_WORKER_CONTAINER on the worker)" >&2; return 1; }
        [ "$(date +%s)" -lt "$deadline" ] || { echo "adapter: not serving after ${ADAPTER_READY_TIMEOUT}s" >&2; return 1; }
        sleep 2
    done
}

adapter_stop() {
    docker stop -t 20 "$ADAPTER_HEAD_CONTAINER" >/dev/null 2>&1 || true
    _ssh "docker stop -t 20 '$ADAPTER_WORKER_CONTAINER'" >/dev/null 2>&1 || true
    docker rm -f "$ADAPTER_HEAD_CONTAINER" >/dev/null 2>&1 || true
    _ssh "docker rm -f '$ADAPTER_WORKER_CONTAINER'" >/dev/null 2>&1 || true
}

adapter_health() {
    curl -fsS -m 10 -o /dev/null "http://127.0.0.1:${ADAPTER_PORT}/health"
}

adapter_describe() {
    printf 'dir    : %s\n' "$RECIPE_DIR"
    printf 'model  : %s\n' "${ADAPTER_MODEL_ID:-$(_cfg MODEL_NAME)}"
    printf 'api    : http://127.0.0.1:%s/v1\n' "${ADAPTER_PORT:-$(_port)}"
    printf 'head   : %s\n' "$ADAPTER_HEAD_CONTAINER"
    printf 'worker : %s on %s\n' "$ADAPTER_WORKER_CONTAINER" "$WORKER_SSH"
}
