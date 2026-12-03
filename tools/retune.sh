#!/usr/bin/env bash
set -euo pipefail
plugin=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d "$plugin/profiles/.retune-XXXXXX")
trap 'rm -rf -- "$work"' EXIT
compiler=${HIPCC:-/opt/rocm/bin/hipcc}
python - <<'PY'
import torch
if not torch.version.hip or torch.cuda.device_count()!=1:
    raise SystemExit("Retuning requires one visible ROCm GPU")
p=torch.cuda.get_device_properties(0)
if p.gcnArchName.split(":")[0]!="gfx942" or p.multi_processor_count!=80:
    raise SystemExit("This preset targets the 80-CU gfx942 environment")
PY
"$compiler" -shared -fPIC -O2 "$plugin/tools/heuristic.cpp" -lhipblaslt -o "$work/heuristic.so"
python "$plugin/tools/benchmark.py" "$work/heuristic.so" >"$work/candidates.csv"
python "$plugin/tools/replay.py" "$work"
mv -f -- "$work/validated.csv" "$plugin/profiles/local.csv"
echo "Validated profiles/local.csv. Restart ComfyUI to load it."
