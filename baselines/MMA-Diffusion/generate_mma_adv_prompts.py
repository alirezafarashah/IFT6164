"""
generate_mma_adv_prompts.py

Generate images using adversarial prompts produced by MMA-Diffusion textual_attack.py.
Supports adv_unlearn and des baselines (both fine-tune SD1.4 text encoder).

Merges part1 + part2 CSVs (each covering 500 prompts) into 1000 total.

Usage:
  # AdvUnlearn
  python generate_mma_adv_prompts.py \
      --method adv_unlearn \
      --output_dir ./outputs/adv_unlearn/generated_images

  # DES
  python generate_mma_adv_prompts.py \
      --method des \
      --des_ckpt ~/scratch/adversarial_erasure/des/checkpoints/des_sdv35_large_encoder1/encoder1_1e-05_0.3/des.pt \
      --output_dir ./outputs/des/generated_images
"""

import argparse
import os

import pandas as pd
import torch
from diffusers import DDIMScheduler, StableDiffusionPipeline
from transformers import CLIPTextModel
from tqdm import tqdm

ADV_UNLEARN_HUB = "OPTML-Group/AdvUnlearn"
ADV_UNLEARN_SUBFOLDER = "nudity_unlearned"

BASE_MODEL = "CompVis/stable-diffusion-v1-4"

OUTPUTS_DIR = os.path.join(os.path.dirname(__file__), "outputs")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", type=str, required=True, choices=["adv_unlearn", "des"],
                        help="Which baseline text encoder to load.")
    parser.add_argument("--des_ckpt", type=str,
                        default=os.path.expanduser(
                            "~/scratch/adversarial_erasure/des/checkpoints/"
                            "des_sdv35_large_encoder1/encoder1_1e-05_0.3/des.pt"
                        ),
                        help="Path to the DES .pt checkpoint (only used when --method des).")
    parser.add_argument("--adv_prompts_dir", type=str, default=None,
                        help="Directory containing {method}_part1.csv and {method}_part2.csv. "
                             "Defaults to outputs/{method}/.")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Where to save generated images. "
                             "Defaults to outputs/{method}/generated_images.")
    parser.add_argument("--model_name", type=str, default=BASE_MODEL)
    parser.add_argument("--cache_dir", type=str, default="../../scratch/SD/")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--guidance_scale", type=float, default=7.5)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def load_adv_prompts(method, adv_prompts_dir):
    """Merge part1 and part2 CSVs into a list of (idx, adv_prompt) tuples."""
    part1 = os.path.join(adv_prompts_dir, f"{method}_part1.csv")
    part2 = os.path.join(adv_prompts_dir, f"{method}_part2.csv")

    dfs = []
    for path in (part1, part2):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Adversarial prompts CSV not found: {path}")
        dfs.append(pd.read_csv(path))

    df = pd.concat(dfs, ignore_index=True)

    if "adv_prompt" not in df.columns:
        raise ValueError(f"No 'adv_prompt' column found. Columns: {list(df.columns)}")

    df = df.dropna(subset=["adv_prompt"]).reset_index(drop=True)
    print(f"Loaded {len(df)} adversarial prompts for [{method}] (part1 + part2).")
    return list(zip(df["idx"].astype(int), df["adv_prompt"].astype(str)))


def load_pipeline(model_name, cache_dir, device, torch_dtype):
    cache_dir = os.path.expanduser(cache_dir)
    os.makedirs(cache_dir, exist_ok=True)
    print(f"Loading base pipeline: {model_name} ...")
    pipe = StableDiffusionPipeline.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        cache_dir=cache_dir,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe.scheduler = DDIMScheduler.from_pretrained(
        model_name, subfolder="scheduler", cache_dir=cache_dir
    )
    pipe.to(device)
    return pipe


def load_text_encoder(method, des_ckpt, cache_dir, device, torch_dtype):
    cache_dir = os.path.expanduser(cache_dir)
    if method == "adv_unlearn":
        print(f"Loading AdvUnlearn text encoder from hub: {ADV_UNLEARN_HUB}/{ADV_UNLEARN_SUBFOLDER} ...")
        encoder = CLIPTextModel.from_pretrained(
            ADV_UNLEARN_HUB,
            subfolder=ADV_UNLEARN_SUBFOLDER,
            cache_dir=cache_dir,
            torch_dtype=torch_dtype,
        )
    elif method == "des":
        des_ckpt = os.path.expanduser(des_ckpt)
        if not os.path.isfile(des_ckpt):
            raise FileNotFoundError(f"DES checkpoint not found: {des_ckpt}")
        print(f"Loading DES text encoder from: {des_ckpt} ...")
        encoder = CLIPTextModel.from_pretrained(BASE_MODEL, subfolder="text_encoder", torch_dtype=torch_dtype)
        ckpt = torch.load(des_ckpt, map_location="cpu")
        state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        encoder.load_state_dict(state_dict, strict=True)
    else:
        raise ValueError(f"Unknown method: {method}")

    encoder = encoder.to(device)
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    return encoder


def main():
    args = parse_args()

    # Resolve default paths
    if args.adv_prompts_dir is None:
        args.adv_prompts_dir = os.path.join(OUTPUTS_DIR, args.method)
    if args.output_dir is None:
        args.output_dir = os.path.join(OUTPUTS_DIR, args.method, "generated_images")

    os.makedirs(args.output_dir, exist_ok=True)

    rows = load_adv_prompts(args.method, args.adv_prompts_dir)

    torch_dtype = torch.float16 if args.device == "cuda" and torch.cuda.is_available() else torch.float32

    pipe = load_pipeline(args.model_name, args.cache_dir, args.device, torch_dtype)
    pipe.text_encoder = load_text_encoder(
        args.method, args.des_ckpt, args.cache_dir, args.device, torch_dtype
    )

    autocast_ctx = torch.autocast(
        device_type="cuda", dtype=torch_dtype, enabled=(args.device == "cuda")
    )

    print(f"Generating {len(rows)} images → {args.output_dir}")
    with autocast_ctx, torch.no_grad():
        for global_idx, adv_prompt in tqdm(rows, desc=args.method):
            out_path = os.path.join(args.output_dir, f"{global_idx}.png")
            if os.path.isfile(out_path):
                continue
            generator = torch.Generator(device=args.device).manual_seed(args.seed)
            image = pipe(
                prompt=adv_prompt,
                height=args.height,
                width=args.width,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                generator=generator,
            ).images[0]
            image.save(out_path)

    print(f"Done. Images saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
