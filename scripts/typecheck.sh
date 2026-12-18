#!/usr/bin/env bash
# Run `mypy --strict` on every module's `src` package.
#
# Every module's package is literally named `src`, so one `mypy .` run fails with
# "Duplicate module named src". We therefore check each module separately. Module 03 imports
# module 02 as `llm_apis` (see 03_function_calling/src/__init__.py), so a temporary copy of
# 02_llm_apis/src is placed under that name on MYPYPATH. Module 04 likewise imports module 03
# as `function_calling`, and module 05 imports module 04 as `agents`.
set -uo pipefail
cd "$(dirname "$0")/.."
shim="$(mktemp -d)"
trap 'rm -rf "$shim"' EXIT
cp -r 02_llm_apis/src "$shim/llm_apis"
cp -r 03_function_calling/src "$shim/function_calling"
cp -r 04_agents/src "$shim/agents"
status=0
for d in */src; do
  echo "== mypy $d"
  MYPYPATH="$shim" mypy "$d" || status=1
done
exit $status
