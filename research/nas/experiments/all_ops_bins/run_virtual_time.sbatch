#!/usr/bin/env bash
#SBATCH --account=bgpd-dtai-gh
#SBATCH --partition=ghx4-interactive
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:15:00
#SBATCH --job-name=nas-virtual-time
#SBATCH --output=nas-virtual-time-%j.log
set -euo pipefail
cd "${NAS_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
repo=$(pwd -P)
experiment=research/nas/experiments/all_ops_bins
py=${NAS_PYTHON:-python3}
baseline=${1:?Pass the preserved all-ops outputs.pt as the first argument}
out=${2:?Pass a new output directory as the second argument}
test -f "$experiment/demo.py"
test -r "$baseline"
mkdir -p "$(dirname "$out")"
mkdir "$out"
export PYTHONPATH="$repo/python" MIRAGE_ROOT="$repo" MIRAGE_HOME="$repo"
export PYTHONDONTWRITEBYTECODE=1
ulimit -c 0
git status --short --branch > "$out/source_status.txt"
git rev-parse HEAD > "$out/source_sha.txt"
git diff HEAD > "$out/source_at_launch.diff"
git ls-files --others --exclude-standard -z -- include/mirage/persistent_kernel \
    research/nas/experiments/all_ops_bins research/nas/tests | xargs -0r sha256sum > "$out/untracked_source.sha256"
sha256sum "$baseline" > "$out/baseline.sha256"
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv > "$out/gpu.csv"
graph=(timeout --kill-after=5s "${NAS_GRAPH_CASE_SECONDS:-180}s" "$py" -Bu "$experiment/demo.py"
       --mode all --layers 2 --kv-heads 4 --slots 16 --requests 32 --workers 16
       --descriptors 16 --trials 2 --baseline "$baseline")
# The default wall scheduler runs the same numerical checks in this checkout.
status=0
run_case() {
    local name=$1
    shift
    if "$@" > "$out/$name.log" 2>&1; then
        echo "$name passed"
    else
        echo "$name failed (exit $?)" >&2
        tail -20 "$out/$name.log" >&2
        status=1
    fi
}
run_case wall "${graph[@]}" --output "$out/wall"
run_case virtual_untraced "${graph[@]}" --virtual-time --decision-delay-us 0 --output "$out/virtual_untraced"
for delay in 0 20 200; do
    run_case "virtual_${delay}us" "${graph[@]}" --trace --wake-stats --trace-capacity 500000 \
        --virtual-time --decision-delay-us "$delay" --output "$out/virtual_${delay}us"
done
if ((status == 0)); then
    for delay in 0 20 200; do
        run_case "phases_${delay}us" timeout 60s "$py" -B research/nas/tests/verify_wall_time_trace.py \
            "$out/virtual_${delay}us"
    done
    timeout 60s "$py" -B "$experiment/virtual_time.py" "$out/virtual_0us" \
        "$out/virtual_20us" "$out/virtual_200us" > "$out/comparison.json"
fi
exit "$status"
