# verl-SpeCo with new backend installation guide

Last updated: 12/24/2026

**IMPORTANT: It is critical to use CANN==9.1.0**

## Configure environment
1. Create environment (venv)
    ```bash
        python3.12 -m venv venv
        source venv/bin/activate
    ```
1. Create environment (conda)
    ```bash
        conda create --prefix=./venv python=3.12
        conda activate <path-to-conda-env>

        conda install -c conda-forge gcc_linux-aarch64=10.3.0 gxx_linux-aarch64=10.3.0
        export CC=$CONDA_PREFIX/bin/aarch64-conda-linux-gnu-gcc
        export CXX=$CONDA_PREFIX/bin/aarch64-conda-linux-gnu-g++
    ```

1. Download the necessary repositories:
    - Verl
    ```bash
    git clone --depth 1 --branch release/v0.9.0 https://github.com/verl-project/verl.git
    ```
    - vLLM
    ```bash
    git clone --depth 1 --branch v0.27.1 https://github.com/vllm-project/vllm.git
    ```
    - vLLM-Ascend
    ```bash
    git clone --depth 1 --branch v0.27.1rc1 https://gitcode.com/gh_mirrors/v1/vllm-ascend.git
    ```
    - Megatron-LM
    ```bash
    git clone --depth 1 --branch core_r0.16.2 https://github.com/NVIDIA/Megatron-LM.git
    ```
    - MindSpeed
    ```bash
    git clone -b core_r0.16.2 https://gitcode.com/Ascend/MindSpeed.git
    ```
    - Megatron-Bridge
    ```bash
    git clone https://github.com/NVIDIA-NeMo/Megatron-Bridge.git
    cd Megatron-Bridge
    git checkout de93536e9028ecf1e4dc28603dc80f336dcdfe59
    cd ..
    ```

    After downloading your paths should look like this:
    ```
    ROOT_DIR/
        ├── Verl/
        ├── verl-SpeCo/
        ├── vllm/
        ├── vllm-ascend/
        ├── Megatron-Bridge/
        ├── Megatron-LM/
        └── MindSpeed/
    ```

1. Installation of requirements:
Run the environment requirements installation by the follow script:
```bash
bash verl-SpeCo/tools/setup_env.sh
```

## Selfcheck
After setup your environment should look like this (only the most important libraries are shown):
```bash
datasets                                4.3.0
accelerate                              1.14.0
hydra-core                              1.3.5
mbridge                                 0.15.1
megatron-core                           0.16.2
mindspeed                               0.16.0
multiprocess                            0.70.16
numpy                                   2.3.5
setuptools                              80.10.2
tokenizers                              0.22.2
torch                                   2.10.0
torch_npu                               2.10.0.post4
TransferQueue                           0.1.10
transformers                            5.14.1
triton                                  3.5.0
triton_ascend                           3.2.2
vllm                                    0.27.1+empty
vllm_ascend                             0.27.1rc1
debugpy                                 1.8.0
```

1. Run baseline
```bash
bash verl-SpeCo/examples/run_qwen3-4b_actor_fsdp2_drafter_dspark_vllm_npu.sh
```