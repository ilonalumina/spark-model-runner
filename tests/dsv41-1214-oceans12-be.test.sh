#!/usr/bin/env bash
set -uo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
work="$(mktemp -d)"; trap 'rm -rf "$work"' EXIT
fail=0; pass=0
ok() { pass=$((pass + 1)); }
bad() { fail=$((fail + 1)); echo "FAIL: $*"; }

mkdir -p "$work/bin" "$work/recipe/docker" "$work/data"

write_cfg() {
    cat >"$work/recipe/docker/oceans12.env" <<CFG
IMAGE=oceans12
O12_REV=de4b09b
DATA=$work/data
HEAD_IP=192.0.2.1
WORKER_IP=192.0.2.2
HEAD_VERBS=mlx_a
WORKER_VERBS=mlx_b
PORT=8888
BIND=127.0.0.1
REMOTE_BIND=
API_KEY_FILE=
MODEL_NAME=oceans-12
MAX_SLOTS=24
KV_TOKENS=1048576
READ_CHUNK=4096
TRIM_OFF=0
TRIM_ON=0
CFG
}

cat >"$work/bin/docker" <<'STUB'
#!/usr/bin/env bash
echo "docker $*" >>"$STUB_LOG"
case "$1 $2" in
  "image inspect") case "$*" in
      *org.oceans12.revision*) echo "${STUB_REV:-de4b09b}" ;;
      *RootFS.Layers*) echo "${STUB_IDENTITY:-same}" ;;
      *) echo "sha256:x" ;; esac ;;
  "inspect") echo "true" ;;
esac
STUB

cat >"$work/bin/ssh" <<'STUB'
#!/usr/bin/env bash
echo "ssh $*" >>"$STUB_LOG"
for a; do last="$a"; done
case "$last" in *"docker run"*) cat >"$STUB_LOG.worker-stdin" ;; esac
case "$last" in
  *org.oceans12.revision*) echo "${STUB_W_REV:-${STUB_REV:-de4b09b}}" ;;
  *RootFS.Layers*) echo "${STUB_W_IDENTITY:-${STUB_IDENTITY:-same}}" ;;
  *MemAvailable*) echo "${STUB_W_MEM:-120000}" ;;
  *"State.Running"*) echo "true" ;;
esac
STUB

cat >"$work/bin/curl" <<'STUB'
#!/usr/bin/env bash
echo "curl $*" >>"$STUB_LOG"
exit 0
STUB

chmod +x "$work/bin/docker" "$work/bin/ssh" "$work/bin/curl"
export PATH="$work/bin:$PATH" STUB_LOG="$work/stub.log"
: >"$STUB_LOG"

RECIPE_DIR="$work/recipe"
HEAD_IP=192.0.2.1 WORKER_IP=192.0.2.2 HEAD_IB=mlx_a WORKER_IB=mlx_b WORKER_SSH=worker
# shellcheck disable=SC1090
source "$here/adapters/DeepSeek-V4.1-Flash/dsv41-1214-oceans12-be.sh"

write_cfg
if _identity_ok 2>/dev/null; then ok; else bad "valid default config passes _identity_ok"; fi

r0="$(_run_cmd 0 4096)" || bad "rank 0 command failed"
r1="$(_run_cmd 1 4096)" || bad "rank 1 command failed"

for want in "--name oceans12-head" "--init" "--stop-timeout 20" \
            "DS41J_TRIM_OFF=0" "DS41J_TRIM_ON=0" "DS41J_PREFILL_CHUNK=4096" \
            "--bind 127.0.0.1:8888" "--model-name oceans-12" "--verbs mlx_a" \
            "--peers 192.0.2.1:29620\\,192.0.2.2:29620"; do
    case "$r0" in *"$want"*) ok ;; *) bad "rank 0 argv lacks $want: $r0" ;; esac
done
for want in "DS41_MIN_FREE_MIB=1024" "DS41J_CKPT_MAX=160" "DS41_DEFAULT_TOP_P=0.95" "DS41_DEFAULT_TOP_K=20"; do
    case "$r0" in *"$want"*) ok ;; *) bad "rank 0 default lacks $want: $r0" ;; esac
    case "$r1" in *"$want"*) ok ;; *) bad "rank 1 default lacks $want: $r1" ;; esac
done
case "$r0" in *--vision*) ok ;; *) bad "images are on when VISION is unset: $r0" ;; esac
case "$r0$r1" in *seccomp*) bad "no seccomp profile is passed unless given" ;; *) ok ;; esac

sed -i '/^TRIM_/d' "$work/recipe/docker/oceans12.env"
r2="$(_run_cmd 0 4096)"
case "$r2" in *"DS41J_TRIM_OFF=0 "*"DS41J_TRIM_ON=0 "*) ok ;; *) bad "trims are off when unset: $r2" ;; esac
printf '%s\n' MIN_FREE_MIB=2048 CKPT_MAX=64 VISION=0 TOP_P=1 TOP_K=0 TRIM_OFF=0.30 TRIM_ON=0.15 >>"$work/recipe/docker/oceans12.env"
r2="$(_run_cmd 0 4096)"
for want in "DS41_MIN_FREE_MIB=2048" "DS41J_CKPT_MAX=64" "DS41_DEFAULT_TOP_P=1 " "DS41_DEFAULT_TOP_K=0 " "DS41J_TRIM_OFF=0.30" "DS41J_TRIM_ON=0.15"; do
    case "$r2" in *"$want"*) ok ;; *) bad "configured value $want is passed: $r2" ;; esac
done
case "$r2" in *--vision*) bad "VISION=0 turns images off: $r2" ;; *) ok ;; esac
r2="$(_run_cmd 1 4096)"
case "$r2" in *"DS41J_CKPT_MAX=64"*) ok ;; *) bad "the worker gets CKPT_MAX: $r2" ;; esac
case "$r1" in *--vision*) bad "the worker takes no --vision" ;; *) ok ;; esac
write_cfg

for want in "--name oceans12-worker" "/opt/oceans12/ds41j_worker" \
            "rank1.ds41j" "--rank 1" "--verbs mlx_b" "DS41J_PREFILL_CHUNK=4096"; do
    case "$r1" in *"$want"*) ok ;; *) bad "rank 1 argv lacks $want: $r1" ;; esac
done
case "$r0" in *--env-file*|*/run/oceans12/key*) bad "rank 0 passes key mount or --env-file without API_KEY_FILE" ;; *) ok ;; esac

sed -i 's/^HEAD_VERBS=.*/HEAD_VERBS=mlx_a,mlx_c/;s/^WORKER_VERBS=.*/WORKER_VERBS=mlx_b,mlx_d/' "$work/recipe/docker/oceans12.env"
if _identity_ok 2>/dev/null; then ok; else bad "two-rail verbs list passes _identity_ok"; fi

write_cfg; sed -i 's/^PORT=.*/PORT=8000/' "$work/recipe/docker/oceans12.env"
if _identity_ok 2>/dev/null && [ "$(_port)" = 8000 ]; then ok; else bad "upstream default PORT=8000 passes"; fi

write_cfg; sed -i 's/^PORT=.*/PORT=99999/' "$work/recipe/docker/oceans12.env"
if _identity_ok 2>/dev/null; then bad "out-of-range PORT is refused"; else ok; fi

write_cfg; sed -i 's/^BIND=.*/BIND=192.0.2.1/;s/^REMOTE_BIND=.*/REMOTE_BIND=--allow-remote-bind/' "$work/recipe/docker/oceans12.env"
if _identity_ok 2>/dev/null; then bad "interface-only BIND is refused"; else ok; fi

write_cfg; sed -i 's/^BIND=.*/BIND=localhost/' "$work/recipe/docker/oceans12.env"
if _identity_ok 2>/dev/null; then ok; else bad "BIND=localhost passes"; fi

write_cfg; sed -i 's/^BIND=.*/BIND=0.0.0.0/' "$work/recipe/docker/oceans12.env"
if _identity_ok 2>/dev/null; then bad "BIND=0.0.0.0 without REMOTE_BIND is refused"; else ok; fi
sed -i 's/^REMOTE_BIND=.*/REMOTE_BIND=--allow-remote-bind/' "$work/recipe/docker/oceans12.env"
if _identity_ok 2>/dev/null; then ok; else bad "BIND=0.0.0.0 with --allow-remote-bind passes"; fi
r0="$(_run_cmd 0 4096)" || bad "rank 0 with remote bind failed"
case "$r0" in *"--bind 0.0.0.0:8888 --allow-remote-bind"*) ok ;; *) bad "rank 0 carries --allow-remote-bind: $r0" ;; esac

mkdir -p "$work/keys"
printf 'super-secret-value\n' >"$work/keys/o12.key"
chmod 0644 "$work/keys/o12.key"
write_cfg; sed -i "s#^API_KEY_FILE=.*#API_KEY_FILE=$work/keys/o12.key#" "$work/recipe/docker/oceans12.env"
if _identity_ok 2>/dev/null; then bad "API_KEY_FILE with mode 0644 is refused"; else ok; fi
chmod 0600 "$work/keys/o12.key"
if _identity_ok 2>/dev/null; then ok; else bad "API_KEY_FILE with mode 0600 passes"; fi
r0="$(_run_cmd 0 4096)" || bad "rank 0 with API_KEY_FILE failed"
r1="$(_run_cmd 1 4096)" || bad "rank 1 with API_KEY_FILE failed"
case "$r0" in *"--mount type=bind\\,source=$work/keys/o12.key\\,target=/run/oceans12/key\\,readonly"*) ok ;; *) bad "rank 0 mounts key with --mount type=bind readonly: $r0" ;; esac
case "$r0" in *"sh -ec"*"/run/oceans12/key"*) ok ;; *) bad "rank 0 reads key via sh -ec wrapper: $r0" ;; esac
case "$r0" in *--env-file*|*super-secret-value*) bad "rank 0 must not expose key via --env-file or argv: $r0" ;; *) ok ;; esac
case "$r1" in *--env-file*|*/run/oceans12/key*) bad "rank 1 must not receive API_KEY_FILE" ;; *) ok ;; esac

printf 'DS41_API_KEY=\n' >"$work/keys/empty.key"
chmod 0600 "$work/keys/empty.key"
write_cfg; sed -i "s#^API_KEY_FILE=.*#API_KEY_FILE=$work/keys/empty.key#" "$work/recipe/docker/oceans12.env"
if _identity_ok 2>/dev/null; then bad "DS41_API_KEY= blank key file is refused by _identity_ok"; else ok; fi
if _run_cmd 0 4096 >/dev/null 2>&1; then bad "DS41_API_KEY= blank key file is refused by _run_cmd"; else ok; fi

printf '\n' >"$work/keys/blank.key"
chmod 0600 "$work/keys/blank.key"
write_cfg; sed -i "s#^API_KEY_FILE=.*#API_KEY_FILE=$work/keys/blank.key#" "$work/recipe/docker/oceans12.env"
if _identity_ok 2>/dev/null; then bad "newline-only key file is refused"; else ok; fi

printf '  \t\v\f \n' >"$work/keys/ws.key"
chmod 0600 "$work/keys/ws.key"
write_cfg; sed -i "s#^API_KEY_FILE=.*#API_KEY_FILE=$work/keys/ws.key#" "$work/recipe/docker/oceans12.env"
if _identity_ok 2>/dev/null; then bad "whitespace-only key file is refused"; else ok; fi

printf 'DS41_API_KEY=  \t\v\f\n' >"$work/keys/pref-ws.key"
chmod 0600 "$work/keys/pref-ws.key"
write_cfg; sed -i "s#^API_KEY_FILE=.*#API_KEY_FILE=$work/keys/pref-ws.key#" "$work/recipe/docker/oceans12.env"
if _identity_ok 2>/dev/null; then bad "DS41_API_KEY= whitespace-only key file is refused"; else ok; fi

printf 'ab\0cd\n' >"$work/keys/nul.key"
chmod 0600 "$work/keys/nul.key"
write_cfg; sed -i "s#^API_KEY_FILE=.*#API_KEY_FILE=$work/keys/nul.key#" "$work/recipe/docker/oceans12.env"
if _identity_ok 2>/dev/null; then bad "NUL-containing key file is refused"; else ok; fi

printf 'no-newline-token' >"$work/keys/nonl.key"
chmod 0600 "$work/keys/nonl.key"
write_cfg; sed -i "s#^API_KEY_FILE=.*#API_KEY_FILE=$work/keys/nonl.key#" "$work/recipe/docker/oceans12.env"
if _identity_ok 2>/dev/null; then ok; else bad "no-final-newline key file passes"; fi

run_adapter_wrapper() {
    local kpath="$1"
    local script="${_O12_KEY_WRAPPER//\/run\/oceans12\/key/$kpath}"
    sh -ec "$script" _ sh -c 'printf "ENV=%s ARGS=%s\n" "${DS41_API_KEY:-UNSET}" "$*"' _ ok-arg
}
out="$(run_adapter_wrapper "$work/keys/o12.key")" && [ "$out" = "ENV=super-secret-value ARGS=ok-arg" ] && ok || bad "adapter wrapper loads raw key: $out"
out="$(run_adapter_wrapper "$work/keys/nonl.key")" && [ "$out" = "ENV=no-newline-token ARGS=ok-arg" ] && ok || bad "adapter wrapper loads no-final-newline key: $out"
printf 'DS41_API_KEY=prefixed-val\r\n' >"$work/keys/pref.key"; chmod 0600 "$work/keys/pref.key"
out="$(run_adapter_wrapper "$work/keys/pref.key")" && [ "$out" = "ENV=prefixed-val ARGS=ok-arg" ] && ok || bad "adapter wrapper strips DS41_API_KEY= and CR: $out"
if run_adapter_wrapper "$work/keys/empty.key" >/dev/null 2>&1; then bad "adapter wrapper fails on DS41_API_KEY= empty key"; else ok; fi
if run_adapter_wrapper "$work/keys/ws.key" >/dev/null 2>&1; then bad "adapter wrapper fails on whitespace-only key"; else ok; fi
if run_adapter_wrapper "$work/keys/pref-ws.key" >/dev/null 2>&1; then bad "adapter wrapper fails on DS41_API_KEY= whitespace key"; else ok; fi
if run_adapter_wrapper "$work/keys/nul.key" >/dev/null 2>&1; then bad "adapter wrapper fails on NUL byte in key"; else ok; fi
if run_adapter_wrapper "$work/keys/nonexistent" >/dev/null 2>&1; then bad "adapter wrapper fails on missing key file"; else ok; fi
chmod 000 "$work/keys/pref.key"
if [ "$(id -u)" -ne 0 ]; then
    if run_adapter_wrapper "$work/keys/pref.key" >/dev/null 2>&1; then bad "adapter wrapper fails on unreadable key file"; else ok; fi
else
    ok
fi
chmod 0600 "$work/keys/pref.key"

write_cfg; sed -i 's/^READ_CHUNK=.*/READ_CHUNK=16384/' "$work/recipe/docker/oceans12.env"
if _identity_ok 2>/dev/null; then bad "invalid READ_CHUNK is refused"; else ok; fi

write_cfg
export STUB_REV=de4b09b STUB_IDENTITY=same
unset STUB_W_REV STUB_W_IDENTITY
if _image_ready 2>/dev/null; then ok; else bad "matching image passes _image_ready"; fi
export STUB_W_IDENTITY=other
if _image_ready 2>/dev/null; then bad "mismatched image layers refused"; else ok; fi
unset STUB_W_IDENTITY
export STUB_W_REV=99e6125
if _image_ready 2>/dev/null; then bad "mismatched image revision refused"; else ok; fi
unset STUB_W_REV

write_cfg
: >"$STUB_LOG"
ADAPTER_PORT=8888
if adapter_start 2>/dev/null; then ok; else bad "valid adapter_start succeeds"; fi
head_line="$(grep -n "docker run.*oceans12-head" "$STUB_LOG" | head -1 | cut -d: -f1)"
worker_line="$(grep -n "ssh .*docker run.*oceans12-worker" "$STUB_LOG" | head -1 | cut -d: -f1)"
[ -n "$head_line" ] && [ -n "$worker_line" ] && [ "$head_line" -lt "$worker_line" ] && ok || bad "head starts before worker ($head_line vs $worker_line)"
grep -q "curl .*127.0.0.1:8888/health" "$STUB_LOG" && ok || bad "readiness probes configured port 8888"
grep -q "seccomp" "$STUB_LOG" && bad "a recipe without docker/seccomp.json starts without a profile" || ok

printf '{"defaultAction":"SCMP_ACT_ERRNO"}\n' >"$work/recipe/docker/seccomp.json"
: >"$STUB_LOG"
if adapter_start 2>/dev/null; then ok; else bad "adapter_start succeeds with docker/seccomp.json"; fi
grep -q "^docker run.*--security-opt seccomp=$work/recipe/docker/seccomp.json" "$STUB_LOG" && ok || bad "the head gets docker/seccomp.json"
grep -q "^ssh .*cat | docker run.*--security-opt seccomp=/dev/stdin.*oceans12-worker\|^ssh .*cat | docker run.*oceans12-worker.*--security-opt seccomp=/dev/stdin" "$STUB_LOG" && ok || bad "the worker reads the profile from stdin"
cmp -s "$STUB_LOG.worker-stdin" "$work/recipe/docker/seccomp.json" && ok || bad "the worker is sent docker/seccomp.json"
rm "$work/recipe/docker/seccomp.json"

: >"$STUB_LOG"
adapter_stop
grep -q "docker stop -t 20 oceans12-head" "$STUB_LOG" && ok || bad "head stopped with 20s timeout"
grep -q "ssh .*docker stop -t 20 'oceans12-worker'" "$STUB_LOG" && ok || bad "worker stopped with 20s timeout"

echo "passed $pass, failed $fail"
[ "$fail" = 0 ]
