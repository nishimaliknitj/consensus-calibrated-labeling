#!/bin/bash
# Copy the exact experiment code and the small result reports from the training server into this repository.
# Run it on the server, from the repository root:
#     bash scripts/collect_from_pod.sh /workspace/xview_o3plp_tgrs
# Copies only code (*.py, *.sh, *.md, *.yaml) and text reports; never data, weights, runs or logs.
set -eu
SRC=${1:-/workspace/xview_o3plp_tgrs}
DST=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$DST/scripts/experiments/nwpu" "$DST/results/raw"
copy_code(){ find "$1" -maxdepth 1 -type f \( -name "*.py" -o -name "*.sh" -o -name "*.md" -o -name "*.yaml" \) \
    ! -name "* (*" ! -name "demo_*" ! -name "make_backup.sh" -exec cp -n {} "$2" \; ; }
copy_code "$SRC/scripts" "$DST/scripts/experiments"
copy_code "$SRC/scripts/nwpu" "$DST/scripts/experiments/nwpu"
# text reports (< 2 MB each) behind the paper's tables
find "$SRC/reports" "$SRC/data" -maxdepth 4 -type f \( -name "*report*.txt" -o -name "label_quality.txt" -o -name "bootstrap_test.txt" \) \
    -size -2M | while read -r f; do rel=${f#$SRC/}; mkdir -p "$DST/results/raw/$(dirname "$rel")"; cp -n "$f" "$DST/results/raw/$rel"; done
# safety check: nothing that looks like a secret or a personal path should be committed
if grep -rIl -E "api[_-]?key|token|password|secret" "$DST/scripts/experiments" ; then
  echo "WARNING: the files above contain words like key/token/password - check them before 'git add'."
fi
echo "copied: $(find "$DST/scripts/experiments" -type f | wc -l) code files, $(find "$DST/results/raw" -type f | wc -l) reports"
