set -e
# 子 Bash 找不到 conda 时使用服务器上的 Miniconda 安装
if command -v conda >/dev/null 2>&1; then
    CONDA_BASE=$(conda info --base)
else
    CONDA_BASE=/root/miniconda3
fi
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate faithfusion

ROOT_DIR="$PWD"
# 导出模块搜索路径为项目根目录                                                                                        
export PYTHONPATH="$ROOT_DIR:$PYTHONPATH"

python tools/eval.py \
    --resume_from work_dirs/faithfusion/omnire_difix/id_0_cam_2_0_-1/checkpoint_final.pth \
    render.render_novel.difix_post=true \
    render.render_novel.lane_shift_dist=-3.0