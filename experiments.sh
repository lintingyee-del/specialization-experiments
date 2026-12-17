#!/usr/bin/env bash
# Run from this checkout after activating the Python environment.
set -euo pipefail
cd "$(dirname "$0")"
out="${OUT:-runs}"
data="${DATA:-data}"
batch="${BATCH:-16}"
micro="${MICRO:-4}"
length="${MAX_LENGTH:-4096}"
run_model() {
    python -u run.py "$1" --model "$2" --out "$out/$3" --data "$data" \
        --micro "$micro" --batch "$batch" --max-length "$length"
}
case "${1:-help}" in
    prepare)
        python prepare.py --data "$data" --download-db
        python run.py check --data "$data"
        ;;
    pilot)
        run_model pilot Qwen/Qwen2.5-1.5B-Instruct pilot
        python budget.py "$out/pilot"
        ;;
    full)
        run_model full Qwen/Qwen2.5-1.5B-Instruct main
        ;;
    cross)
        if [[ ! -f "$out/main/evaluation.csv" ]]; then
            echo 'Run the full 1.5B experiment first, or point OUT at its parent directory.' >&2
            exit 1
        fi
        run_model cross Qwen/Qwen2-1.5B-Instruct early
        run_model cross Qwen/Qwen3-1.7B late
        python report.py "$out/early" "$out/main" "$out/late" --cross "$out/cross"
        ;;
    pilot7)
        run_model pilot Qwen/Qwen2.5-7B-Instruct pilot7
        python budget.py "$out/pilot7"
        ;;
    full7)
        run_model full Qwen/Qwen2.5-7B-Instruct large
        ;;
    *)
        echo 'Usage: bash experiments.sh {prepare|pilot|full|cross|pilot7|full7}'
        exit 2
        ;;
esac
