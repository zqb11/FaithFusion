#!/bin/bash
# 单卡并行训练 DeepAccident 场景
set -e

if command -v conda >/dev/null 2>&1; then
    CONDA_BASE=$(conda info --base)
else
    CONDA_BASE=/root/miniconda3
fi
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate faithfusion

ROOT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=0

start_timestep=0
end_timestep=-1
output_root="${OUTPUT_ROOT:-work_dirs/faithfusion}"
project="omnire_difix"

moving_step_size=-1.0
fix_start_step=3000
fix_interval=2000
max_parallel=2

run_case() {
    local scene_idx=$1
    local expname="id_0_cam_${scene_idx}_${start_timestep}_${end_timestep}"
    local run_dir="$output_root/$project/$expname"
    local console_log="$run_dir/console.log"

    mkdir -p "$run_dir"
    printf '启动场景 %s，日志 %s\n' "$scene_idx" "$console_log"
    exec python "$ROOT_DIR/tools/train_with_gen.py" \
        --config_file configs/faithfusion/omnire_with_gen.yaml \
        --output_root "$output_root" \
        --project "$project" \
        --run_name "$expname" \
        dataset=deepaccident/1cams \
        data.scene_idx="$scene_idx" \
        data.start_timestep="$start_timestep" \
        data.end_timestep="$end_timestep" \
        data.pixel_source.load_smpl=True \
        data.data_root=data/deepaccident/processed/mini \
        diffusion.dist_max="$moving_step_size" \
        diffusion.difix_start_step="$fix_start_step" \
        diffusion.difix_fix_interval="$fix_interval" >> "$console_log" 2>&1
}

declare -A active_cases=()
failed_status=0

finish_case() {
    local pid=$1
    local status=$2
    local scene_idx=${active_cases[$pid]}

    unset 'active_cases[$pid]'
    if (( status == 0 )); then
        printf '场景 %s 已完成\n' "$scene_idx"
    else
        printf '场景 %s 失败，退出码 %s\n' "$scene_idx" "$status" >&2
        if (( failed_status == 0 )); then
            failed_status=$status
        fi
    fi
}

reap_exited_cases() {
    local pid status
    for pid in "${!active_cases[@]}"; do
        if ! kill -0 "$pid" 2>/dev/null; then
            status=0
            wait "$pid" || status=$?
            finish_case "$pid" "$status"
        fi
    done
}

wait_for_case() {
    local finished_pid status=0
    # 快速退出的任务可能已不在 wait -n 的候选列表中，随后按 PID 回收。
    wait -n -p finished_pid "${!active_cases[@]}" 2>/dev/null || status=$?
    if [[ -n ${finished_pid:-} ]]; then
        finish_case "$finished_pid" "$status"
    fi
    reap_exited_cases
}

stop_active_cases() {
    if (( ${#active_cases[@]} > 0 )); then
        kill -TERM "${!active_cases[@]}" 2>/dev/null || true
        wait
    fi
}
trap 'stop_active_cases; exit 130' INT
trap 'stop_active_cases; exit 143' TERM

for scene_idx in 1 2 3 4 5 6; do
    reap_exited_cases
    while (( ${#active_cases[@]} >= max_parallel && failed_status == 0 )); do
        wait_for_case
    done
    if (( failed_status != 0 )); then
        break
    fi

    run_case "$scene_idx" &
    active_cases[$!]=$scene_idx
done

while (( ${#active_cases[@]} > 0 )); do
    wait_for_case
done
exit "$failed_status"
