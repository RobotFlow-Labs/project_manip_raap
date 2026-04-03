export CUDA_VISIBLE_DEVICES=0

python inference.py --image demo/drawer.jpg --task open_the_drawer --enable-affordance --prompt "open drawer" --config configs/config.yaml