#!/bin/bash
#SBATCH --job-name=fl_energy_heat
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --constraint=L40S
#SBATCH --exclude=babel-o9-24,babel-o5-16,babel-p9-28,babel-t5-28,babel-p9-20
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --output=/home/skolawol/fl_energy_heat_%j.out
# Diagnostic for l40s_iteration_energy.md: does a heat-soaked card explain the gap (104 against the
# paper's 119 mJ per iteration)? The paper's harness ran TensorRT fp32 (5 windows of 60 s after
# 10 s of warm-up, about 5 min at about 300-320 W) right before the fp16 windows. Here: build the
# fp16 engine first (-n 1), 30 s idle, then fp32 `firstlight energy` with -n 37500 (3 repeats of
# about 100 s, the heat soak), then at once the fp16 build and the paper's fp16 engine with the same
# settings as job 11363828. The spec is job 11363828's. power.csv logs W, use, C and MHz each second.
# Launch: rsync the repo to babel:firstlight-energy/ as in l40s_iteration_energy.sbatch, then
#   sbatch firstlight-energy/plan/experiments/l40s_iteration_energy_heat.sbatch
set -u
REPO=${FL_REPO:-$HOME/firstlight-energy}
D=/data/user_data/$USER
OUT=$HOME/firstlight_runs/l40s_energy_heat_${SLURM_JOB_ID}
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
SPEC=$HOME/firstlight_runs/l40s_energy_11363828/spec
[ -e "$SPEC/spec.json" ] || { echo "no spec at $SPEC"; exit 1; }
PAPER=$D/e1/work/sudoku_mlp/dyn_H3_b1_fp16.engine
E="python -m firstlight energy $SPEC/spec.json $SPEC/step_b1.onnx --toolchain tensorrt"
cd "$OUT"
echo "$(date -u) prebuild fp16"; $E --precision fp16 -n 1 > prebuild.log 2>&1 || { echo "prebuild failed"; exit 1; }
sleep 30
nvidia-smi --query-gpu=power.draw,temperature.gpu,clocks.sm --format=csv,noheader | sed 's/^/before heat: /'
echo "$(date -u) heat soak: fp32"; $E --precision fp32 -n 37500 || { echo "fp32 run failed"; exit 1; }
nvidia-smi --query-gpu=power.draw,temperature.gpu,clocks.sm --format=csv,noheader | sed 's/^/after heat: /'
echo "$(date -u) energy: FirstLight build, fp16, heat-soaked"; $E --precision fp16 -n 37500 || { echo "fp16 run failed"; exit 1; }
echo "$(date -u) energy: the paper's engine, heat-soaked"; $E --engine "$PAPER" -n 37500 || echo "paper engine run failed"
echo "$(date -u) done; results in $OUT"
