#!/usr/bin/env bash
set -u
export PATH=/usr/local/miniconda3/envs/py312/bin:$PATH
root=/workspace/mla-validation-56462bd
cd "$root/code"
export PYTHONPATH="$root/deps:$PWD"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
python -m uv run --no-project --offline --python /usr/local/miniconda3/envs/py312/bin/python python -c 'import torch,transformers; print(torch.__version__, transformers.__version__,torch.cuda.get_device_name(0))' > "$root/results/environment.log" 2>&1
timeout 100s python -m uv run --no-project --offline --python /usr/local/miniconda3/envs/py312/bin/python python -m pytest tests/unit/draft_attention/test_mla.py tests/unit/test_p21_mla_reference.py tests/unit/test_p22_mla_weight_update.py -q -k 'not cuda' --junitxml="$root/results/regression.xml" > "$root/results/regression.log" 2>&1
echo $? > "$root/results/regression.exit"
timeout 240s python -m uv run --no-project --offline --python /usr/local/miniconda3/envs/py312/bin/python python -m torch.distributed.run --standalone --nproc_per_node=2 --module tools.validate_target_attention_gpu --out "$root/results/matrix" > "$root/results/matrix.log" 2>&1
echo $? > "$root/results/matrix.exit"
timeout 150s python -m uv run --no-project --offline --python /usr/local/miniconda3/envs/py312/bin/python python -m pytest tests/unit/draft_attention/test_mla.py -q -k 'preset_flex_matches_dense and cuda' --junitxml="$root/results/cuda-flex.xml" > "$root/results/cuda-flex.log" 2>&1
echo $? > "$root/results/cuda-flex.exit"
nvidia-smi > "$root/results/gpu-after.log"
echo DONE > "$root/results/done"
