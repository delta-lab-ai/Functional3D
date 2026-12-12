# Functional3D

Code for **Functional3D: Distilling Heterogeneous Functional Priors into 3D Generation**.

[![Project Page](https://img.shields.io/badge/Project-Page-green)](https://autumnyq.github.io/Functional3D)
![Paper](https://img.shields.io/badge/Paper-coming%20soon-lightgrey)
[![Model](https://img.shields.io/badge/Hugging%20Face-Model-ffd21e?logo=huggingface)](https://huggingface.co/delta-lab-ai/Functional3D)

## 1. Install

Set up the [TRELLIS](https://github.com/microsoft/TRELLIS#installation) environment, then run `pip install -r requirements.txt` inside it.

## 2. Download the checkpoint

```bash
wget -P checkpoints https://huggingface.co/delta-lab-ai/Functional3D/resolve/main/functional3d_lora.safetensors
```

## 3. Test

```bash
python scripts/inference.py --image examples/cup.png examples/pipe.png \
    --checkpoint checkpoints/functional3d_lora.safetensors --output outputs
```

This writes `outputs/cup.glb` and `outputs/pipe.glb`. Without `--checkpoint` the same command samples the pretrained TRELLIS model.
