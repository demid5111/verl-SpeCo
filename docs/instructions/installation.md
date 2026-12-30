# verl-SpeCo with new backend installation guide

Last updated: 12/30/2026


1. Build the docker image:
```bash
docker build \
    -f docker/ascend/Dockerfile.ascend_9.0.0_a3 \
    --build-arg VERL_REF=release/v0.9.0 \
    -t verl-speco:megatron .
```

1. Run the docker container:
```bash
docker run -dit \
    --name dspark-megatron \
    --net=host \
    --privileged \
    --shm-size=32g \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v /usr/local/dcmi:/usr/local/dcmi \
    -v /home/data:/home/data \
    verl-speco:megatron \
    /bin/bash
```

1. Get in docker container:
```bash
docker exec -it dspark-megatron bash
```
1. Run the FSDP baseline:
```bash
bash verl-SpeCo/examples/run_qwen3-4b_actor_fsdp2_drafter_dspark_vllm_npu.sh
```
1. Run DSpark Megatron:
```bash
bash verl-SpeCo/examples/run_qwen3-4b_actor_megatron_drafter_dspark_vllm_npu.sh
```
