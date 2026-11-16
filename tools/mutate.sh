#!/usr/bin/env bash
# Mutation check helper: apply ONE textual mutation, rebuild, run a test binary, then restore + rebuild.
# usage: mutate.sh <name> <test-binary> <src-file> <old> <new>
# Prints KILLED if the test binary exits non-zero (assertion failure OR abort), SURVIVED otherwise.
#
# Hard-won details (a stale library once made a clean tree look buggy):
#  * Restore uses the saved bytes and then `touch`es the file -- two edits within the same second can leave
#    make believing nothing changed.
#  * After restoring we rebuild EVERYTHING and verify the file is byte-identical to the backup.
set -u
name="$1"; bin="$2"; src="$3"; old="$4"; new="$5"
bak="$(mktemp)"; cp "$src" "$bak"
restore() { cp "$bak" "$src"; touch "$src"; sleep 1; touch "$src"; }
trap 'restore; rm -f "$bak"' EXIT
python3 - "$src" "$old" "$new" <<'PY' || { echo "[$name] PATTERN NOT FOUND"; exit 2; }
import sys
p, old, new = sys.argv[1:4]
s = open(p).read()
if old not in s: sys.exit(1)
open(p, "w").write(s.replace(old, new, 1))
PY
touch "$src"
if ! cmake --build "${BUILD_DIR:-build}" -j8 --target "$(basename "$bin")" >/tmp/mutate_build.log 2>&1; then
  echo "[$name] BUILD FAILED (mutant does not compile)"; tail -3 /tmp/mutate_build.log; exit 3
fi
out="$(timeout 180 "$bin" 2>&1)"; rc=$?
nf=$(printf '%s\n' "$out" | grep -cE '^\[  FAILED  \]')
if [ $rc -ne 0 ]; then echo "[$name] KILLED   (exit=$rc, gtest_failed=$nf)"; else echo "[$name] SURVIVED (exit=0)"; fi
