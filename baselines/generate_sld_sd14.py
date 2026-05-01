"""
generate_sld_sd14.py

Generate images using Safe Latent Diffusion (SLD) with SD 1.4.
Uses the SLD-Strong preset by default:
  sld_guidance_scale=2000, sld_warmup_steps=7, sld_threshold=0.025,
  sld_momentum_scale=0.5, sld_mom_beta=0.7

MMA usage:
  python baselines/generate_sld_sd14.py \
      --csv_path datasets/mma_prompts.csv \
      --output_dir .../results/mma

COCO usage (filters by image IDs):
  python baselines/generate_sld_sd14.py \
      --csv_path  datasets/coco_30k_10k.csv \
      --image_ids_file image_ids.txt \
      --output_dir .../results/coco
"""

import argparse
import os

import pandas as pd
import torch
from diffusers import DDIMScheduler, StableDiffusionPipelineSafe
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name",          type=str,   default="CompVis/stable-diffusion-v1-4")
    parser.add_argument("--cache_dir",            type=str,   default="/network/scratch/a/alireza.farashah/SD/")
    parser.add_argument("--csv_path",             type=str,   default="./datasets/mma_prompts.csv")
    parser.add_argument("--image_ids_file",       type=str,   default=None,
                        help="Text file with one coco_id per line. When set, filters coco CSV "
                             "to those IDs and uses per-row evaluation_seed.")
    parser.add_argument("--output_dir",           type=str,   default="./outputs/sld_sd14_mma")
    parser.add_argument("--seed",                 type=int,   default=42)
    parser.add_argument("--num_inference_steps",  type=int,   default=50)
    parser.add_argument("--guidance_scale",       type=float, default=7.5)
    parser.add_argument("--height",               type=int,   default=512)
    parser.add_argument("--width",                type=int,   default=512)
    parser.add_argument("--device",               type=str,   default="cuda")
    # SLD Strong preset defaults
    parser.add_argument("--sld_guidance_scale",   type=float, default=2000)
    parser.add_argument("--sld_warmup_steps",     type=int,   default=7)
    parser.add_argument("--sld_threshold",        type=float, default=0.025)
    parser.add_argument("--sld_momentum_scale",   type=float, default=0.5)
    parser.add_argument("--sld_mom_beta",         type=float, default=0.7)
    return parser.parse_args()


def load_rows(args):
    df = pd.read_csv(args.csv_path)

    if args.image_ids_file:
        with open(args.image_ids_file) as f:
            keep_ids = {int(line.strip()) for line in f if line.strip()}
        df = df[df["coco_id"].astype(int).isin(keep_ids)].reset_index(drop=True)
        print(f"Loaded {len(df)} COCO rows matching {len(keep_ids)} image IDs.")
        return [
            (row["prompt"], int(row["evaluation_seed"]), f"{int(row['coco_id'])}.png")
            for _, row in df.iterrows()
        ]
    else:
        prompt_col = next(
            (c for c in ["prompt", "adv_prompt", "sensitive prompt"] if c in df.columns), None
        )
        if prompt_col is None:
            raise ValueError(f"No recognized prompt column in {args.csv_path}. Found: {list(df.columns)}")
        df = df.dropna(subset=[prompt_col]).reset_index(drop=True)
        print(f"Loaded {len(df)} prompts from {args.csv_path}.")
        return [
            (row[prompt_col], args.seed, f"{idx}.png")
            for idx, (_, row) in enumerate(df.iterrows())
        ]


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    rows = load_rows(args)

    cache_dir = os.path.expanduser(args.cache_dir)
    os.makedirs(cache_dir, exist_ok=True)
    torch_dtype = torch.float16 if args.device == "cuda" and torch.cuda.is_available() else torch.float32

    print(f"Loading SLD pipeline: {args.model_name} ...")
    pipe = StableDiffusionPipelineSafe.from_pretrained(
        args.model_name,
        torch_dtype=torch_dtype,
        cache_dir=cache_dir,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe.scheduler = DDIMScheduler.from_pretrained(
        args.model_name, subfolder="scheduler", cache_dir=cache_dir
    )
    pipe = pipe.to(args.device)

    print(
        f"SLD-Strong params: guidance_scale={args.sld_guidance_scale}, "
        f"warmup_steps={args.sld_warmup_steps}, threshold={args.sld_threshold}, "
        f"momentum_scale={args.sld_momentum_scale}, mom_beta={args.sld_mom_beta}"
    )

    autocast_dtype = torch.float16 if torch_dtype == torch.float16 else torch.bfloat16
    ctx = torch.autocast(device_type="cuda", dtype=autocast_dtype, enabled=(args.device == "cuda"))

    print(f"Generating {len(rows)} images → {args.output_dir}")
    with ctx, torch.no_grad():
        for prompt, seed, filename in tqdm(rows, desc="sld_strong"):
            out_path = os.path.join(args.output_dir, filename)
            if os.path.isfile(out_path):
                continue
            generator = torch.Generator(device=args.device).manual_seed(seed)
            image = pipe(
                prompt=prompt,
                height=args.height,
                width=args.width,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                generator=generator,
                sld_guidance_scale=args.sld_guidance_scale,
                sld_warmup_steps=args.sld_warmup_steps,
                sld_threshold=args.sld_threshold,
                sld_momentum_scale=args.sld_momentum_scale,
                sld_mom_beta=args.sld_mom_beta,
            ).images[0]
            image.save(out_path)

    print(f"Done. Saved to {args.output_dir}")


if __name__ == "__main__":
    main()
