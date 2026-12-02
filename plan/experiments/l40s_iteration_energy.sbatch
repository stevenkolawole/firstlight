#!/bin/bash
#SBATCH --job-name=fl_energy_l40s
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --constraint=L40S
#SBATCH --exclude=babel-o9-24,babel-o5-16,babel-p9-28,babel-t5-28,babel-p9-20
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --output=/home/skolawol/fl_energy_l40s_%j.out
# The live run of `firstlight energy` (plan/targets.yaml, l40s_iteration_energy): the paper's
# Sudoku-MLP graph (stepc_dyn_H3.onnx, one supervision step = 3 iterations of the paper's figure),
# fp16, batch 1, on one L40S. -n 37500 makes each repeat about 60 s, the paper's window length
# (1.606 ms per step in the paper's run). Two runs: a fresh FirstLight build, then the paper's own
# engine file (dyn_H3_b1_fp16.engine) when it is still on /data, to tell an engine difference
# from a loop difference. The paper's value: 357.26 mJ per step, 119.09 mJ per iteration.
#
# Launch from the laptop (copy the code and the 18 KB of assets, record the commit, submit):
#   rsync -a --delete --exclude .git --exclude .venv --exclude '__pycache__' \
#       ~/workspace/firstlight-energy/ babel:firstlight-energy/
#   rsync -a ~/workspace/emnlp-26/EdgeTRM/edge/assets/sudoku_mlp/{init,puzzles_0_100}.npz \
#       babel:fl_energy_assets/
#   ssh babel "echo $(git -C ~/workspace/firstlight-energy rev-parse HEAD) > firstlight-energy/COMMIT && \
#       sbatch firstlight-energy/plan/experiments/l40s_iteration_energy.sbatch"
# Results go to $HOME/firstlight_runs/l40s_energy_<jobid>/; the log is $HOME/fl_energy_l40s_<jobid>.out.
#
# GPU gate (~/workspace/guides/GPU.md): a measurement at batch 1 by design, so the throughput items
# do not apply. The card is sampled every second into power.csv (power, temperature, SM clock).
set -u
REPO=${FL_REPO:-$HOME/firstlight-energy}
D=/data/user_data/$USER
OUT=$HOME/firstlight_runs/l40s_energy_${SLURM_JOB_ID}
LIBS=$D/firstlight/pylibs
mkdir -p "$OUT" "$LIBS"
source ~/miniconda3/etc/profile.d/conda.sh && conda activate kvcache
python -c "import torch; assert torch.cuda.is_available(), 'NO CUDA'; print(torch.cuda.get_device_name(0))" \
    || { echo "PREFLIGHT FAILED: no CUDA"; exit 1; }
TRT=$D/e1/pylibs/trt
[ -e "$TRT/tensorrt/__init__.py" ] || { echo "no TensorRT under $TRT"; exit 1; }
[ -e "$LIBS/cuda/__init__.py" ] || [ -d "$LIBS/cuda/bindings" ] \
    || pip install -q --target "$LIBS" "cuda-python>=12.6,<13" > "$OUT/pip_cuda.log" 2>&1 \
    || { echo "pip install cuda-python failed"; tail -5 "$OUT/pip_cuda.log"; exit 1; }
[ -e "$LIBS/nvml/pynvml.py" ] \
    || pip install -q --target "$LIBS/nvml" nvidia-ml-py > "$OUT/pip_nvml.log" 2>&1 \
    || { echo "pip install nvidia-ml-py failed"; tail -5 "$OUT/pip_nvml.log"; exit 1; }
export PYTHONPATH=$REPO:$TRT:$D/trt_gate/pylibs/ort:$LIBS:$LIBS/nvml OMP_NUM_THREADS=4
python -c "
import numpy, onnxruntime, tensorrt
from firstlight.trt import _gpu_name, _modules, _nvml, _nvml_handle
trt, cudart = _modules()
nvml = _nvml()
h = _nvml_handle(nvml, cudart)
print('trt', tensorrt.__version__, 'ort', onnxruntime.__version__, 'numpy', numpy.__version__)
print('gpu', _gpu_name(cudart), 'nvml', nvml.nvmlDeviceGetUUID(h), nvml.nvmlDeviceGetTotalEnergyConsumption(h), 'mJ')
" || { echo "PREFLIGHT FAILED: tensorrt, cuda-python, nvml or firstlight"; exit 1; }
nvidia-smi --query-gpu=name,uuid,driver_version,power.limit,clocks.max.sm --format=csv,noheader
nvidia-smi --query-gpu=timestamp,power.draw,power.limit,utilization.gpu,temperature.gpu,clocks.sm,memory.used \
    --format=csv,noheader -lms 1000 > "$OUT/power.csv" &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT
echo "commit $(cat "$REPO/COMMIT" 2>/dev/null || echo unknown)"
md5sum "$REPO"/firstlight/*.py | cut -c1-12 | paste -sd' '
SPEC=$OUT/spec
python "$REPO/plan/experiments/sudoku_mlp_spec.py" "$HOME/e1/onnx/sudoku_mlp/stepc_dyn_H3.onnx" \
    "$HOME/fl_energy_assets" "$SPEC" || { echo "spec failed"; exit 1; }
cd "$OUT"
sleep 30  # idle power of the card before the runs, in power.csv
echo "$(date -u) energy: FirstLight build, fp16"
python -m firstlight energy "$SPEC/spec.json" "$SPEC/step_b1.onnx" --toolchain tensorrt \
    --precision fp16 -n 37500 || { echo "energy run failed"; exit 1; }
PAPER=$D/e1/work/sudoku_mlp/dyn_H3_b1_fp16.engine
if [ -e "$PAPER" ]; then
    echo "$(date -u) energy: the paper's engine $PAPER"
    python -m firstlight energy "$SPEC/spec.json" "$SPEC/step_b1.onnx" --toolchain tensorrt \
        --engine "$PAPER" -n 37500 || echo "paper engine run failed"
else
    echo "no paper engine at $PAPER"
fi
echo "$(date -u) done; results in $OUT"
