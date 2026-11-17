#!/usr/bin/env bash
# Mutation check for code that can only be built/tested on the GPU pod.
# usage: mutate_remote.sh <name> <test-target> <src-file> <old> <new>      (run from the repo root on the Mac)
# Syncs the mutated source to the pod, rebuilds only <test-target>, runs it, then restores the source on BOTH sides.
# Requires MINISGL_KUBE_CONTEXT, MINISGL_KUBE_NAMESPACE, MINISGL_POD_NAME (default "gpu-test"),
# MINISGL_REMOTE_DIR (default "/root/mini-sglang-cpp") and MINISGL_SITE_PACKAGES set in the environment.
set -u
name="$1"; target="$2"; src="$3"; old="$4"; new="$5"
pod="${MINISGL_POD_NAME:-gpu-test}"
remote_dir="${MINISGL_REMOTE_DIR:-/root/mini-sglang-cpp}"
: "${MINISGL_KUBE_CONTEXT:?set MINISGL_KUBE_CONTEXT}" "${MINISGL_KUBE_NAMESPACE:?set MINISGL_KUBE_NAMESPACE}" "${MINISGL_SITE_PACKAGES:?set MINISGL_SITE_PACKAGES}"
KC="kubectl --context $MINISGL_KUBE_CONTEXT -n $MINISGL_KUBE_NAMESPACE"
bak="$(mktemp)"; cp "$src" "$bak"
restore() { cp "$bak" "$src"; touch "$src"; rm -f "$bak"; }
trap restore EXIT
python3 - "$src" "$old" "$new" <<'PY' || { echo "[$name] PATTERN NOT FOUND"; exit 2; }
import sys
p, old, new = sys.argv[1:4]
s = open(p).read()
if old not in s: sys.exit(1)
open(p, "w").write(s.replace(old, new, 1))
PY
touch "$src"
# Sync the WHOLE working tree first (the tests may have changed too), then overwrite the mutated file.
if [ -z "${SKIP_SYNC:-}" ]; then
  tar --exclude='./build*' --exclude='./.git' -cf - . 2>/dev/null | $KC exec -i "$pod" -- bash -c "tar xf - -C $remote_dir 2>/dev/null"
fi
cat "$src" | $KC exec -i "$pod" -- bash -c "cat > $remote_dir/$src && touch $remote_dir/$src"
out=$($KC exec "$pod" -- bash -lc "cd $remote_dir && cmake --build build-gpu -j16 --target $target > mut.log 2>&1 || { echo BUILDFAIL; tail -5 mut.log; exit 0; }; export MINISGL_SITE_PACKAGES=$MINISGL_SITE_PACKAGES CUDA_VISIBLE_DEVICES=0; ${MUT_ENV:-} timeout 900 ./build-gpu/tests/gpu/$target > mut_run.log 2>&1; echo RC=\$?" 2>&1)
if echo "$out" | grep -q BUILDFAIL; then echo "[$name] BUILD FAILED"; echo "$out" | tail -4; exit 3; fi
rc=$(echo "$out" | grep -o 'RC=[0-9]*' | tail -1 | cut -d= -f2)
if [ -z "$rc" ]; then echo "[$name] INVALID (no exit code captured; do not count as killed)"; echo "$out" | tail -3; exit 4; fi
if [ "$rc" != "0" ]; then echo "[$name] KILLED   (exit=$rc)"; else echo "[$name] SURVIVED (exit=0)"; fi
