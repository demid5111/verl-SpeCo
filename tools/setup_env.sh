#!/bin/bash
set -ex

source /usr/local/Ascend/nnal/atb/set_env.sh
source /usr/local/Ascend/ascend-toolkit/set_env.sh

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
ROOT_DIR=$( dirname -- $( dirname -- "${SCRIPT_DIR}" ))
echo ${ROOT_DIR}

PIP="python -m pip install --no-input"

echo "Start installation"
# ----------------------------------------------- torch/torch-npu

echo "Install torch, torch-npu"

${PIP} --upgrade pip packaging "setuptools==80.10.2"
${PIP} torch==2.10.0 --index-url https://mirrors.huaweicloud.com/repository/pypi/simple/
${PIP} torch_npu==2.10.0.post4 --no-deps
${PIP} torchvision==0.25.0 torchaudio==2.10.0
${PIP} triton==3.5.0
${PIP} triton-ascend==3.2.2 --extra-index-url https://mirrors.huaweicloud.com/repository/pypi --trusted-host mirrors.huaweicloud.com
${PIP} attrs==24.2.0 --index-url https://mirrors.huaweicloud.com/repository/pypi/simple/
${PIP} pyyaml "numpy<2.0.0"

# ----------------------------------------------- Verl

echo "Install Verl"

export GIT_SSL_NO_VERIFY=true
cd ${ROOT_DIR}/Verl
${PIP} -r requirements-npu.txt
python -m pip install -e .
${PIP} tensorboard math_verify prefix_grouper
cd ..

echo "Verl has been installed successfully!"

# ----------------------------------------------- Verl-Speco

echo "Installing Verl-Speco"

cd ${ROOT_DIR}/Verl-Speco
python -m pip install -e .
echo "Verl-Speco has been installed successfully!"
cd ..

# ----------------------------------------------- Megatron-LM/Mindspeed/Megatron-Bridge

echo "Install Megatron-LM/MindSpeed/Megatron-Bridge"

cd ${ROOT_DIR}/MindSpeed
pip install -e . --no-build-isolation
cd ..

cd ${ROOT_DIR}/Megatron-LM
pip install -e . --no-build-isolation
cd ..

cd ${ROOT_DIR}/Megatron-Bridge
pip install -e . --no-deps
python -c "import mbridge,os;print(os.path.dirname(mbrodge.__file__))"
${PIP} "nvidia-modelopt[torch]>=0.37.0" flash-linear-attention==0.5.0 qwen_vl_utils viztracer mathruler
cd ..

echo "Megatron-LM, MinSpeed and Megatron-Bridge have been installed successfully!"

# ----------------------------------------------- MBridge patch 

echo "Patching Megatron-Bridge"

export PYTHONPATH=/mnt/shared/f84370866/Verl-speco/Megatron-Bridge/src:${PYTHONPATH}
export MEGATRON_BRIDGE_ROOT="${ROOT_DIR}/Megatron-Bridge/"
cd ${ROOT_DIR}/Megatron-Bridge/src/
python ${ROOT_DIR}/Verl-Speco/patch/megatron_bridge_patch.py
cd ..

echo "Megatron-Bridge has been patched successfully!"

# ----------------------------------------------- vLLM

echo "Install vLLM"

cd ${ROOT_DIR}/vllm
export VLLM_TARGET_DEVICE=empty
python -m pip install -e .
python -c "import vllm;assert vllm.__version__=='0.27.1', vllm.__version__"
echo "vLLM has been installed successfully!"
cd ..

# ----------------------------------------------- vLLM-Ascend

echo "Installing vLLM-Ascend"

export COMPILE_CUSTOM_KERNELS=1
export SETUPTOOLS_SCM_PRETEND_VERSION=0.27.1rc1
yum install -y patch --setopt=sslverify=false
cd ${ROOT_DIR}/vllm-ascend
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation --no-deps -v -e .
python -c "import vllm_ascend"
echo "vLLM-Ascend has been installed successfully!"
cd ..


pip install "datasets==4.3.0" "accelerate==1.14.0" "hydra-core==1.3.5" "multiprocess==0.70.16" "numpy==2.3.5" "tokenizers==0.22.2" "transformers==5.14.1" "debugpy==1.8.0"

pip list
