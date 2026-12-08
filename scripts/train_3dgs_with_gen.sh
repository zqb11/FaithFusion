#!/bin/bash
# gs-diffusion渐进融合训练
set -e
# 假设 conda 已经在你的 PATH 中
CONDA_BASE=$(conda info --base)
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate faithfusion

ROOT_DIR="$PWD"
# 导出模块搜索路径为项目根目录                                                                                        
export PYTHONPATH="$ROOT_DIR:$PYTHONPATH"

start_timestep=0
end_timestep=-1
output_root="work_dirs/faithfusion/"
project="omnire_difix"

moving_step_size=-1.0 # 每到修复时向外增加的平移距离，有正负号，如：da数据集坐标系下-1.0表示向左平移1m
fix_start_step=3000 # 修复开始步数
fix_interval=2000 # 修复间隔步数

for scene_idx in 0 1 2 3 4 5 6; do
    expname="id_0_cam_${scene_idx}_${start_timestep}_${end_timestep}"

    python "$ROOT_DIR/tools/train_with_gen.py" \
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
        diffusion.difix_fix_interval="$fix_interval"
done