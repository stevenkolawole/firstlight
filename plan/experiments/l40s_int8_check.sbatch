#!/bin/bash
#SBATCH --job-name=fl_trt_l40s
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --constraint=L40S
#SBATCH --exclude=babel-o9-24,babel-o5-16,babel-p9-28,babel-t5-28,babel-p9-20
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/home/skolawol/fl_trt_l40s_%j.out
# The live run of the TensorRT backend (plan/progress.yaml, "TensorRT backend"): on one L40S, the
# DeepThinking example at fp16 (step.onnx) and as an explicit INT8 build (builds/w8a8_sym.onnx, the
# paper's qdq_fp16 flags), 2 iterations each on its 10 inputs, then `check` with no -t, so the
# default of TensorRT 10.13.3.9 applies (cosine 0.8557, output agreement 0.3850).
# Expected: fp16 passes (exit 0), INT8 fails (exit 1); the job then writes AS_EXPECTED.
#
# Launch from the laptop (copy the code, record its commit, submit):
#   rsync -a --delete --exclude .git --exclude .venv --exclude '__pycache__' \
#       ~/workspace/firstlight-trt/ babel:firstlight-trt/
#   ssh babel "echo $(git -C ~/workspace/firstlight-trt rev-parse HEAD) > firstlight-trt/COMMIT && \
#       sbatch firstlight-trt/plan/experiments/l40s_int8_check.sbatch"
# Results (states, engine files, records) go to $HOME/firstlight_runs/l40s_trt_<jobid>/, which the
# login node can read; the log is $HOME/fl_trt_l40s_<jobid>.out.
#
# GPU gate (~/workspace/guides/GPU.md): a correctness run on one card at batch 1 by design (the
# check's protocol), two small engine builds and 40 executions, a few minutes (estimated). The
# card is sampled every second into power.csv; the throughput items do not apply.
#
# TensorRT and ONNX Runtime come from the pylibs that the paper's L40S runs used
# (EdgeTRM/babel_trt_fault_chain.sbatch); cuda-python goes to a pylibs folder of its own.
set -u
REPO=${FL_REPO:-$HOME/firstlight-trt}
D=/data/user_data/$USER
OUT=$HOME/firstlight_runs/l40s_trt_${SLURM_JOB_ID}
LIBS=$D/firstlight/pylibs
mkdir -p "$OUT" "$LIBS"
source ~/miniconda3/etc/profile.d/conda.sh && conda activate kvcache
python -c "import torch; assert torch.cuda.is_available(), 'NO CUDA'; print(torch.cuda.get_device_name(0))" \
    || { echo "PREFLIGHT FAILED: no CUDA"; exit 1; }
TRT=$D/e1/pylibs/trt
if [ ! -e "$TRT/tensorrt/__init__.py" ]; then
    echo "no TensorRT under $TRT; installing tensorrt==10.13.3.9 into $LIBS/trt"
    TRT=$LIBS/trt
    pip install -q --target "$TRT" "tensorrt==10.13.3.9" > "$OUT/pip_trt.log" 2>&1 \
        || { echo "pip install tensorrt failed"; tail -5 "$OUT/pip_trt.log"; exit 1; }
fi
[ -e "$LIBS/cuda/__init__.py" ] || [ -d "$LIBS/cuda/bindings" ] \
    || pip install -q --target "$LIBS" "cuda-python>=12.6,<13" > "$OUT/pip_cuda.log" 2>&1 \
    || { echo "pip install cuda-python failed"; tail -5 "$OUT/pip_cuda.log"; exit 1; }
export PYTHONPATH=$REPO:$TRT:$D/trt_gate/pylibs/ort:$LIBS OMP_NUM_THREADS=4
python -c "
import numpy, onnxruntime, tensorrt
from firstlight.trt import _gpu_name, _modules
trt, cudart = _modules()
print('trt', tensorrt.__version__, 'ort', onnxruntime.__version__, 'numpy', numpy.__version__)
print('gpu', _gpu_name(cudart))
" || { echo "PREFLIGHT FAILED: tensorrt, cuda-python or firstlight does not import"; exit 1; }
nvidia-smi --query-gpu=name,driver_version,power.limit --format=csv,noheader
# GPU gate: one sample a second of this card; the PID is nvidia-smi's own, so the kill stops it.
nvidia-smi --query-gpu=timestamp,power.draw,power.limit,utilization.gpu,memory.used \
    --format=csv,noheader -lms 1000 > "$OUT/power.csv" &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT
echo "commit $(cat "$REPO/COMMIT" 2>/dev/null || echo unknown)"
md5sum "$REPO"/firstlight/*.py | cut -c1-12 | paste -sd' '
EX=$REPO/examples/deepthinking_maze
for run in "fp16 step.onnx" "int8 builds/w8a8_sym.onnx"; do
    set -- $run
    echo "$(date -u) device run $1 ($2)"
    python -m firstlight device "$EX/spec.json" "$EX/$2" -o "$OUT/dt_l40s_$1.npz" \
        --device L40S --toolchain tensorrt --precision "$1" \
        || { echo "device run $1 failed"; exit 1; }
done
python -m firstlight check "$EX/spec.json" --states "$OUT/dt_l40s_fp16.npz"; FP16=$?
python -m firstlight check "$EX/spec.json" --states "$OUT/dt_l40s_int8.npz"; INT8=$?
echo "check exit codes: fp16 $FP16 (want 0), int8 $INT8 (want 1)"
[ "$FP16" = 0 ] && [ "$INT8" = 1 ] && touch "$OUT/AS_EXPECTED"
echo "$(date -u) done; results in $OUT"
