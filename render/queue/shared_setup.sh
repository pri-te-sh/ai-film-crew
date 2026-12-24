#!/bin/bash
# Shared by both forest films, safe to run again: Blender once, MPS once, the two queue runners.
mkdir -p /content/gemini /content/claude; chmod +x /content/queue/blender
[ -x /content/blender/blender ] && echo "Blender already installed" || bash /content/setup.sh
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps CUDA_MPS_LOG_DIRECTORY=/tmp/mpslog; mkdir -p /tmp/mps /tmp/mpslog
[ -e /tmp/mps/control ] && echo "MPS already on" || { nvidia-cuda-mps-control -d; sleep 1; tail -2 /tmp/mpslog/control.log; }
[ -f /content/queue/SLOTS ] || echo 6 > /content/queue/SLOTS
python3 /content/queue/q.py start; python3 /content/queue/q.py status; free -g | sed -n 2p; nproc
