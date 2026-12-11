#!/usr/bin/env bash
# Download the pinned Hugging Face datasets and train the red-cube detector.
#
# Usage: ./run.sh [device] [train.py options...]
#
# The device defaults to $DEVICE, then to cpu. Remaining arguments go to
# train.py, for example:
#   ./run.sh cuda --backbone mobilenet_v3_small \
#     --imagenet-weights weights/mobilenet_v3_small-047dcff4.pth
#
# Environment overrides:
#   PYTHON       interpreter (default: python3)
#   THREADS      worker threads (default: $SLURM_CPUS_PER_TASK or 4)
#   EPOCHS       epochs (default: 30)
#   PARQUET_DIR  downloaded shards (default: data/parquet)
#   CACHE_DIR    prepared cache (default: cache)
#   OUTPUT       checkpoints and metrics (default: results-$device)
#   DOWNLOAD=0   reuse an existing parquet copy instead of downloading

set -euo pipefail
cd "$(dirname "$0")"

device=${DEVICE:-cpu}
if [[ $# -gt 0 && $1 != -* ]]; then
    device=$1
    shift
fi

python=${PYTHON:-python3}
threads=${THREADS:-${SLURM_CPUS_PER_TASK:-4}}
epochs=${EPOCHS:-30}
parquet=${PARQUET_DIR:-data/parquet}
cache=${CACHE_DIR:-cache}
output=${OUTPUT:-results-$device}

export OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1

if [[ "${DOWNLOAD:-1}" != 0 ]]; then
    for dataset in synthetic real; do
        "$python" -B prepare.py download "$dataset" --sources sources.json \
            --parquet "$parquet/$dataset" --workers "$threads"
    done
fi

for dataset in synthetic real; do
    "$python" -B prepare.py prepare "$dataset" --sources sources.json \
        --parquet "$parquet/$dataset" --output "$cache/$dataset" --workers "$threads"
done

args=(--data "$cache" --output "$output" --device "$device" --threads "$threads" --epochs "$epochs")
if [[ -n "${SLURM_JOB_ID:-}" ]] && command -v squeue >/dev/null 2>&1; then
    end_time=$(squeue --noheader --jobs "$SLURM_JOB_ID" --format '%e' || true)
    if [[ -n "$end_time" ]]; then
        args+=(--stop-at "$(( $(date -d "$end_time" +%s) - 90 ))")
    fi
fi

exec "$python" -B train.py "${args[@]}" "$@"
