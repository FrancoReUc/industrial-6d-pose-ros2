# Usage: source scripts/env.sh
# Environment for rendering, GPU inference providers and ROS 2 logging.
export MUJOCO_GL=egl
export PYTHONNOUSERSITE=1

POSE6D_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ROS_LOG_DIR="$POSE6D_ROOT/.cache/ros_log"
export MPLCONFIGDIR="$POSE6D_ROOT/.cache/matplotlib"

POSE6D_PREFIX="${POSE6D_PREFIX:-$HOME/miniforge3/envs/pose6d_ros2}"
export POSE6D_PYTHON="$POSE6D_PREFIX/bin/python"
POSE6D_SITE="$POSE6D_PREFIX/lib/python3.12/site-packages"
export LD_LIBRARY_PATH="$POSE6D_SITE/nvidia/cu13/lib:$POSE6D_SITE/nvidia/cudnn/lib:$POSE6D_SITE/tensorrt_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
