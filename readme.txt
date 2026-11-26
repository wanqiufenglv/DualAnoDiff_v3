 docker run -dt --name lp_dual --restart=always --network=host --gpus all --shm-size 32G -v /data/share12/AICode/liuping/DualAnoDiff:/code/DualAnoDiff -w /code/DualAnoDiff/DualAnoDiff_v2 swr.cn-north-4.myhuaweicloud.com/ddn-k8s/docker.io/pytorch/pytorch:2.2.0-cuda12.1-cudnn8-devel bash

python inference_mvtec_split.py screw scratch_head

uvicorn service.app:app --host 0.0.0.0 --port 8008
