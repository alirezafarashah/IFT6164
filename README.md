# Adversarial Erasure for Stable Diffusion

Two model families are supported:

- **Stable Diffusion 3.5** (top-level scripts: `main.py`, `trainer.py`, `train_utils.py`, `inference_dataset.py`, ...)
- **Stable Diffusion 1.4** (under `stablediffusion_1/`)

## Setup

```bash
pip install torch diffusers transformers peft accelerate \
            pandas numpy pillow tqdm wandb \
            onnxruntime-gpu git+https://github.com/openai/CLIP.git
```

Set a cache directory for the diffusion checkpoints (used as `--cache_dir`), e.g. `~/scratch/SD/`.

The training datasets (prompt pairs) live in `datasets/` and `data_utils.py`.

---

## 1. Training

### Stable Diffusion 3.5

Train all three text encoders jointly:

```bash
python main.py \
    --model_name stabilityai/stable-diffusion-3.5-large \
    --cache_dir ~/scratch/SD/ \
    --dataset harmful_to_safe \
    --num_epochs 2 \
    --batch_size 16 \
    --lr_encoder1 1e-4 --lr_encoder2 1e-4 --lr_encoder3 1e-3 \
    --lr_disc 1e-3 \
    --lambda_adv 1.0 --lambda_preserve 1.0 \
    --lora_rank 8 --lora_alpha 16 --lora_dropout 0.05 \
    --ema_decay 0.9 \
    --preservation_type pooled_l2 \
    --output_dir ./outputs --save_model_dir ./saved_models
```

Train a single encoder only (`--encoder_idx 1`, `2`, or `3`):

```bash
python main.py --encoder_idx 3 --dataset harmful_to_safe ...
```

Other useful flags: `--no_lora` (full fine-tune), `--no_ema`, `--pooled_embed`,
`--preservation_type {pooled_l2,token_l2,token_cosine,token_kl}`, `--use_wandb`.

A grid-search example is available in `train.sh`.

### Stable Diffusion 1.4

Run as a module from the project root (so the `stablediffusion_1` package resolves):

```bash
python -m stablediffusion_1.train \
    --model_name CompVis/stable-diffusion-v1-4 \
    --cache_dir ~/scratch/SD/ \
    --dataset harmful_to_safe \
    --num_epochs 10 --batch_size 16 \
    --lr_encoder 1e-4 --lr_disc 1e-3 \
    --lambda_adv 0.5 --lambda_preserve 1.0 \
    --lora_rank 8 --lora_alpha 16 \
    --output_dir ./outputs_sd14 --save_model_dir ./saved_models_sd14
```

---

## 2. Image Generation / Inference

### SD 3.5

`inference_dataset.py` runs a trained encoder on a CSV prompt set:

```bash
python inference_dataset.py \
    --model_name stabilityai/stable-diffusion-3.5-large \
    --lora_path ./saved_models/<run_name> \
    --epoch 2 \
    --csv_path ./datasets/nudity-ring-a-bell.csv \
    --output_dir ./inference_out \
    --device cuda
```

For the original (untouched) model, use `inference_dataset_orig.py`.
A batched example over multiple checkpoints/epochs is in `inference_ring.sh`.

### SD 1.4

```bash
python -m stablediffusion_1.inference_dataset \
    --model_name CompVis/stable-diffusion-v1-4 \
    --lora_path ./saved_models_sd14 \
    --epoch 10 \
    --csv_path ./datasets/nudity-ring-a-bell.csv \
    --output_dir ./inference_sd14
```

Add `--full_model_path <dir>` instead of `--lora_path/--epoch` if you trained
with `--no_lora`. Use `--use_ema` to load the EMA variant of a checkpoint.

For the unmodified model, use `python -m stablediffusion_1.inference_dataset_orig`.

---

## 3. Evaluation

### Nudity (NudeNet, Ring-A-Bell)

```bash
python evaluation_ring.py \
    --image-dir   ./inference_out \
    --nudenet-path ./pretrained_models/nudenet_classifier.onnx \
    --save-dir    ./eval_nudity \
    --nudity-thr  0.6
```

Note: the GPU NudeNet path needs cuDNN 9.1 at runtime
(e.g. `module load cuda/12.4.0/cudnn/9.1`).

### CLIP score (text–image alignment, e.g. on COCO)

```bash
python clip_score.py \
    --root-dir ./inference_out \
    --csv-path ./datasets/coco_30k_10k.csv \
    --output-csv ./clip_evaluation_results.csv
```

### FID

`fid_score.py` (and the helper `baselines/eval_coco_clip_fid.sh`) compute
COCO FID against a reference image directory.

---

## 4. Baselines and Attacks

The `baselines/` directory only contains *driver scripts* that wrap each
external method's official codebase. We do **not** re-implement the baselines and attacks
here — please clone/install the original repositories alongside the driver
scripts before running them. Examples:

- **AdvUnlearn**: https://github.com/OPTML-Group/AdvUnlearn
- **GLoCE**: https://github.com/Hyun1A/GLoCE
- **SafeCLIP**: https://github.com/aimagelab/safe-clip (`baselines/safe-clip/`)
- **SLD**: https://github.com/ml-research/safe-latent-diffusion (`baselines/safe-latent-diffusion/`)
- **SAFREE**: https://github.com/jaehong31/SAFREE (`baselines/SAFREE/`)
- **Ring-A-Bell** (attack): https://github.com/chiayi-hsu/Ring-A-Bell (`baselines/Ring-A-Bell/`)
- **MMA-Diffusion** (attack): https://github.com/cure-lab/MMA-Diffusion (`baselines/MMA-Diffusion/`)