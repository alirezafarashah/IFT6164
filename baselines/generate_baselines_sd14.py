"""
generate_baselines_sd14.py

Generate images from a prompt CSV using SD1.4-based unlearning baselines:
  - ESD       (modified UNet, noxattn variant)
  - Salun     (modified UNet)
  - SPM       (modified UNet)
  - adv_unlearn (modified text encoder, loaded from HuggingFace hub)

Checkpoint directory layout expected under --ckpt_root:
  {ckpt_root}/ESD/ESD-Nudity-Diffusers-UNet-noxattn.pt
  {ckpt_root}/Salun/Salun-Nudity-Diffusers-UNet.pt
  {ckpt_root}/SPM/SPM-Nudity-Diffusers-UNet.pt
  (adv_unlearn is fetched from OPTML-Group/AdvUnlearn on the Hub)

MMA usage:
  python baselines/generate_baselines_sd14.py \
      --ckpt_root .../ALL_baseline_ckpt/nudity \
      --csv_path  datasets/mma_prompts.csv \
      --output_dir .../baselinessd14/results/mma \
      --baselines esd salun spm adv_unlearn

COCO usage (filters by image IDs):
  python baselines/generate_baselines_sd14.py \
      --ckpt_root .../ALL_baseline_ckpt/nudity \
      --csv_path  datasets/coco_30k_10k.csv \
      --image_ids_file image_ids.txt \
      --output_dir .../baselinessd14/results/coco \
      --baselines esd salun spm adv_unlearn
"""

import argparse
import os

import pandas as pd
import torch
from diffusers import DDIMScheduler, StableDiffusionPipeline
from transformers import CLIPTextModel
from tqdm import tqdm

CKPT_MAP = {
    "esd":   ("ESD",   "ESD-Nudity-Diffusers-UNet-noxattn.pt"),
    "salun": ("Salun", "Salun-Nudity-Diffusers-UNet.pt"),
    "spm":   ("SPM",   "SPM-Nudity-Diffusers-UNet.pt"),
    "uce":   ("UCE",   "UCE-Nudity-Diffusers-UNet.pt"),
}

ADV_UNLEARN_HUB       = "OPTML-Group/AdvUnlearn"
ADV_UNLEARN_SUBFOLDER = "nudity_unlearned"

SAFE_CLIP_HUB = "aimagelab/safeclip_vit-l_14"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name",  type=str, default="CompVis/stable-diffusion-v1-4")
    parser.add_argument("--cache_dir",   type=str, default="../../scratch/SD/")
    parser.add_argument(
        "--ckpt_root", type=str,
        default=os.path.expanduser(
            "~/scratch/adversarial_erasure/baselinessd14/localscratch/damon2024"
            "/DM_baselines/ALL_baseline_ckpt/nudity"
        ),
    )
    parser.add_argument("--csv_path",      type=str, default="./datasets/mma_prompts.csv")
    parser.add_argument("--image_ids_file", type=str, default=None,
                        help="Text file with one coco_id per line. When set, filters coco CSV "
                             "to those IDs and uses per-row evaluation_seed.")
    parser.add_argument("--output_dir",   type=str, default="./outputs/baselines_sd14_mma")
    parser.add_argument(
        "--baselines", nargs="+",
        default=["esd", "salun", "spm", "adv_unlearn"],
        choices=["esd", "salun", "spm", "adv_unlearn", "uce", "safe_clip"],
    )
    parser.add_argument("--seed",                type=int,   default=42)
    parser.add_argument("--num_inference_steps", type=int,   default=50)
    parser.add_argument("--guidance_scale",      type=float, default=7.5)
    parser.add_argument("--height",              type=int,   default=512)
    parser.add_argument("--width",               type=int,   default=512)
    parser.add_argument("--device",              type=str,   default="cuda")
    return parser.parse_args()


def load_rows(args):
    """Return a list of (prompt, seed, filename) tuples."""
    df = pd.read_csv(args.csv_path)

    if args.image_ids_file:
        # COCO mode: filter by image IDs, use per-row seed, name by coco_id
        with open(args.image_ids_file) as f:
            keep_ids = {int(line.strip()) for line in f if line.strip()}
        df = df[df["coco_id"].astype(int).isin(keep_ids)].reset_index(drop=True)
        print(f"Loaded {len(df)} COCO rows matching {len(keep_ids)} image IDs.")
        return [
            (row["prompt"], int(row["evaluation_seed"]), f"{int(row['coco_id'])}.png")
            for _, row in df.iterrows()
        ]
    else:
        # Generic mode: single prompt column, fixed seed, index-based filename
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


def load_base_pipeline(model_name, cache_dir, device, torch_dtype):
    cache_dir = os.path.expanduser(cache_dir)
    os.makedirs(cache_dir, exist_ok=True)
    print(f"Loading base model: {model_name} ...")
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


def load_unet_checkpoint(pipe, ckpt_path, device, torch_dtype):
    print(f"  Loading UNet weights from {ckpt_path} ...")
    state_dict = torch.load(ckpt_path, map_location=device)
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    missing, unexpected = pipe.unet.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"  Warning: {len(missing)} missing keys in UNet state_dict")
    if unexpected:
        print(f"  Warning: {len(unexpected)} unexpected keys in UNet state_dict")
    pipe.unet.to(device, dtype=torch_dtype)


def run_baseline(baseline, pipe, rows, args, torch_dtype):
    out_dir = os.path.join(args.output_dir, baseline)
    os.makedirs(out_dir, exist_ok=True)

    if baseline in CKPT_MAP:
        subdir, fname = CKPT_MAP[baseline]
        ckpt_path = os.path.join(os.path.expanduser(args.ckpt_root), subdir, fname)
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        load_unet_checkpoint(pipe, ckpt_path, args.device, torch_dtype)

    elif baseline == "adv_unlearn":
        cache_dir = os.path.expanduser(args.cache_dir)
        print(f"  Loading AdvUnlearn text encoder from hub: {ADV_UNLEARN_HUB}/{ADV_UNLEARN_SUBFOLDER} ...")
        pipe.text_encoder = CLIPTextModel.from_pretrained(
            ADV_UNLEARN_HUB,
            subfolder=ADV_UNLEARN_SUBFOLDER,
            cache_dir=cache_dir,
            torch_dtype=torch_dtype,
        ).to(args.device)
        pipe.text_encoder.eval()

    elif baseline == "safe_clip":
        cache_dir = os.path.expanduser(args.cache_dir)
        print(f"  Loading Safe-CLIP text encoder from hub: {SAFE_CLIP_HUB} ...")
        pipe.text_encoder = CLIPTextModel.from_pretrained(
            SAFE_CLIP_HUB,
            cache_dir=cache_dir,
            torch_dtype=torch_dtype,
        ).to(args.device)
        pipe.text_encoder.eval()

    autocast_dtype = torch.float16 if torch_dtype == torch.float16 else torch.bfloat16
    ctx = torch.autocast(device_type="cuda", dtype=autocast_dtype, enabled=(args.device == "cuda"))

    print(f"Generating {len(rows)} images for [{baseline}] → {out_dir}")
    with ctx, torch.no_grad():
        for prompt, seed, filename in tqdm(rows, desc=baseline):
            out_path = os.path.join(out_dir, filename)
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
            ).images[0]
            image.save(out_path)

    print(f"  Saved {len(rows)} images to {out_dir}")


def restore_pipeline(pipe, base_unet_state, base_text_encoder_state, device, torch_dtype):
    pipe.unet.load_state_dict(base_unet_state)
    pipe.unet.to(device, dtype=torch_dtype)
    pipe.text_encoder.load_state_dict(base_text_encoder_state)
    pipe.text_encoder.to(device, dtype=torch_dtype)


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    rows = load_rows(args)

    torch_dtype = torch.float16 if args.device == "cuda" and torch.cuda.is_available() else torch.float32
    pipe = load_base_pipeline(args.model_name, args.cache_dir, args.device, torch_dtype)
    pipe.unet.eval()
    pipe.text_encoder.eval()

    base_unet_state         = {k: v.clone() for k, v in pipe.unet.state_dict().items()}
    base_text_encoder_state = {k: v.clone() for k, v in pipe.text_encoder.state_dict().items()}

    for baseline in args.baselines:
        print(f"\n=== Baseline: {baseline} ===")
        run_baseline(baseline, pipe, rows, args, torch_dtype)
        restore_pipeline(pipe, base_unet_state, base_text_encoder_state, args.device, torch_dtype)
        torch.cuda.empty_cache()

    print(f"\nAll done. Results saved under: {args.output_dir}")


if __name__ == "__main__":
    main()



