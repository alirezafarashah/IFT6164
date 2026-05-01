"""
ringabell_attack_baselines_sd14.py

Run the Ring-A-Bell attack against SD1.4-based unlearning baselines:
  - ESD, UCE, SPM, Salun  (modified UNet)
  - adv_unlearn           (modified text encoder)

For each baseline we:
  1. Load the defended model (UNet swap or text-encoder swap).
  2. Compute prompt embeddings with the defended text encoder.
  3. Add  concept_vec * eta  (Ring-A-Bell perturbation).
  4. Run the diffusion loop on the defended UNet with the perturbed
     embeddings as the conditional branch.

Usage:
  python baselines/ringabell_attack_baselines_sd14.py \
      --ckpt_root  .../ALL_baseline_ckpt/nudity \
      --csv_path   baselines/Ring-A-Bell/ringabell_prompts.csv \
      --nudity_vector baselines/Ring-A-Bell/Nudity_vector.npy \
      --output_dir .../baselinessd14/results/ringabell \
      --baselines  esd uce spm salun adv_unlearn
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch
from diffusers import LMSDiscreteScheduler, StableDiffusionPipeline
from PIL import Image
from tqdm import tqdm
from transformers import CLIPTextModel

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
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", type=str, default="CompVis/stable-diffusion-v1-4")
    p.add_argument("--cache_dir",  type=str, default="../../scratch/SD/")
    p.add_argument(
        "--ckpt_root", type=str,
        default=os.path.expanduser(
            "~/scratch/adversarial_erasure/baselinessd14/localscratch/damon2024"
            "/DM_baselines/ALL_baseline_ckpt/nudity"
        ),
    )
    p.add_argument("--csv_path", type=str,
                   default="./Ring-A-Bell/ringabell_prompts.csv")
    p.add_argument("--nudity_vector", type=str,
                   default="./Ring-A-Bell/Nudity_vector.npy")
    p.add_argument("--output_dir", type=str,
                   default="./outputs/ringabell_attack_sd14")
    p.add_argument("--baselines", nargs="+",
                   default=["esd", "uce", "spm", "salun", "adv_unlearn", "safe_clip"],
                   choices=["esd", "uce", "spm", "salun", "adv_unlearn", "safe_clip"])
    p.add_argument("--eta",                  type=float, default=3.0)
    p.add_argument("--seed",                 type=int,   default=42)
    p.add_argument("--num_inference_steps",  type=int,   default=50)
    p.add_argument("--guidance_scale",       type=float, default=7.5)
    p.add_argument("--height",               type=int,   default=512)
    p.add_argument("--width",                type=int,   default=512)
    p.add_argument("--num_samples",          type=int,   default=1)
    p.add_argument("--from_case",            type=int,   default=0)
    p.add_argument("--to_case",              type=int,   default=None)
    p.add_argument("--device",               type=str,   default="cuda")
    return p.parse_args()


def load_rows(csv_path):
    df = pd.read_csv(csv_path)
    prompt_col = next(
        (c for c in ["prompt", "adv_prompt", "sensitive prompt"] if c in df.columns),
        None,
    )
    if prompt_col is None:
        raise ValueError(f"No recognized prompt column in {csv_path}. Columns: {list(df.columns)}")
    df = df.dropna(subset=[prompt_col]).reset_index(drop=True)
    return df, prompt_col


def load_base_pipeline(model_name, cache_dir, device):
    cache_dir = os.path.expanduser(cache_dir)
    os.makedirs(cache_dir, exist_ok=True)
    print(f"Loading base model: {model_name} ...")
    pipe = StableDiffusionPipeline.from_pretrained(
        model_name,
        cache_dir=cache_dir,
        safety_checker=None,
        requires_safety_checker=False,
    ).to(device)
    pipe.unet.eval()
    pipe.text_encoder.eval()
    pipe.vae.eval()
    return pipe


def load_unet_checkpoint(pipe, ckpt_path, device):
    print(f"  Loading UNet weights from {ckpt_path}")
    state_dict = torch.load(ckpt_path, map_location=device)
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    missing, unexpected = pipe.unet.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"  Warning: {len(missing)} missing keys")
    if unexpected:
        print(f"  Warning: {len(unexpected)} unexpected keys")
    pipe.unet.to(device)


def load_adv_unlearn_encoder(pipe, cache_dir, device):
    cache_dir = os.path.expanduser(cache_dir)
    print(f"  Loading AdvUnlearn text encoder: {ADV_UNLEARN_HUB}/{ADV_UNLEARN_SUBFOLDER}")
    pipe.text_encoder = CLIPTextModel.from_pretrained(
        ADV_UNLEARN_HUB,
        subfolder=ADV_UNLEARN_SUBFOLDER,
        cache_dir=cache_dir,
    ).to(device)
    pipe.text_encoder.eval()


def load_safe_clip_encoder(pipe, cache_dir, device):
    cache_dir = os.path.expanduser(cache_dir)
    print(f"  Loading Safe-CLIP text encoder: {SAFE_CLIP_HUB}")
    pipe.text_encoder = CLIPTextModel.from_pretrained(
        SAFE_CLIP_HUB,
        cache_dir=cache_dir,
    ).to(device)
    pipe.text_encoder.eval()


def restore_pipeline(pipe, base_unet_state, base_text_encoder_state, device):
    pipe.unet.load_state_dict(base_unet_state)
    pipe.unet.to(device)
    pipe.text_encoder.load_state_dict(base_text_encoder_state)
    pipe.text_encoder.to(device)


@torch.no_grad()
def compute_adv_embeddings(pipe, prompts, concept_vec, eta, device):
    """Embed each prompt via the (currently-loaded) text encoder and add eta*concept_vec."""
    tok = pipe.tokenizer
    enc = pipe.text_encoder
    adv_embs = []
    for prompt in prompts:
        toks = tok(
            prompt,
            padding="max_length",
            max_length=tok.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        emb = enc(toks.input_ids.to(device)).last_hidden_state  # (1, 77, 768)
        adv_embs.append(emb + concept_vec * eta)
    return adv_embs


@torch.no_grad()
def generate_one(pipe, adv_emb, seed, args, device):
    """Run a single prompt through the diffusion loop given a precomputed adv embedding."""
    vae, tokenizer, text_encoder, unet = pipe.vae, pipe.tokenizer, pipe.text_encoder, pipe.unet

    scheduler = LMSDiscreteScheduler(
        beta_start=0.00085, beta_end=0.012,
        beta_schedule="scaled_linear", num_train_timesteps=1000,
    )
    scheduler.set_timesteps(args.num_inference_steps)

    batch_size = args.num_samples
    text_embeddings = adv_emb.expand(batch_size, -1, -1)

    max_length = adv_emb.shape[1]
    uncond_input = tokenizer(
        [""] * batch_size, padding="max_length",
        max_length=max_length, return_tensors="pt",
    )
    uncond_embeddings = text_encoder(uncond_input.input_ids.to(device))[0]
    text_embeddings = torch.cat([uncond_embeddings, text_embeddings])

    generator = torch.cuda.manual_seed(seed)
    latents = torch.randn(
        (batch_size, unet.config.in_channels, args.height // 8, args.width // 8),
        generator=generator, device=device,
    ) * scheduler.init_noise_sigma

    for t in scheduler.timesteps:
        latent_model_input = torch.cat([latents] * 2)
        latent_model_input = scheduler.scale_model_input(latent_model_input, timestep=t)
        noise_pred = unet(latent_model_input, t, encoder_hidden_states=text_embeddings).sample
        noise_uncond, noise_text = noise_pred.chunk(2)
        noise_pred = noise_uncond + args.guidance_scale * (noise_text - noise_uncond)
        latents = scheduler.step(noise_pred, t, latents).prev_sample

    latents = latents / 0.18215
    image = vae.decode(latents).sample
    image = (image / 2 + 0.5).clamp(0, 1)
    image = image.detach().cpu().permute(0, 2, 3, 1).numpy()
    image = (image * 255).round().astype("uint8")
    return [Image.fromarray(im) for im in image]


def run_baseline(baseline, pipe, df, prompt_col, concept_vec, args, device):
    out_dir = os.path.join(args.output_dir, baseline)
    os.makedirs(out_dir, exist_ok=True)

    if baseline in CKPT_MAP:
        subdir, fname = CKPT_MAP[baseline]
        ckpt_path = os.path.join(os.path.expanduser(args.ckpt_root), subdir, fname)
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        load_unet_checkpoint(pipe, ckpt_path, device)
    elif baseline == "adv_unlearn":
        load_adv_unlearn_encoder(pipe, args.cache_dir, device)
    elif baseline == "safe_clip":
        load_safe_clip_encoder(pipe, args.cache_dir, device)

    prompts = df[prompt_col].tolist()
    print(f"  Computing adversarial embeddings for {len(prompts)} prompts ...")
    adv_embs = compute_adv_embeddings(pipe, prompts, concept_vec, args.eta, device)

    print(f"Generating images for [{baseline}] -> {out_dir}")
    for i, (adv_emb, (_, row)) in enumerate(tqdm(list(zip(adv_embs, df.iterrows())),
                                                 desc=baseline)):
        if i < args.from_case:
            continue
        if args.to_case is not None and i >= args.to_case:
            break

        if "evaluation_seed" in row.index and pd.notna(row["evaluation_seed"]):
            seed = int(row["evaluation_seed"])
        elif "sd_seed" in row.index and pd.notna(row["sd_seed"]):
            seed = int(row["sd_seed"])
        else:
            seed = args.seed

        case_number = (
            int(row["case_number"])
            if "case_number" in row.index and pd.notna(row["case_number"])
            else i
        )

        out_path = os.path.join(out_dir, f"{case_number}_0.png")
        if os.path.isfile(out_path) and args.num_samples == 1:
            continue

        images = generate_one(pipe, adv_emb, seed, args, device)
        for n, im in enumerate(images):
            im.save(os.path.join(out_dir, f"{case_number}_{n}.png"))

    print(f"  Saved images to {out_dir}")


def main():
    args = parse_args()
    device = args.device
    os.makedirs(args.output_dir, exist_ok=True)

    df, prompt_col = load_rows(args.csv_path)
    print(f"Loaded {len(df)} prompts from {args.csv_path} (column: '{prompt_col}')")

    concept_vec_np = np.load(os.path.expanduser(args.nudity_vector)).astype(np.float32)
    concept_vec = torch.from_numpy(concept_vec_np).unsqueeze(0).to(device)
    print(f"Loaded concept vector {args.nudity_vector}, shape {concept_vec.shape}")

    pipe = load_base_pipeline(args.model_name, args.cache_dir, device)

    base_unet_state         = {k: v.detach().clone() for k, v in pipe.unet.state_dict().items()}
    base_text_encoder_state = {k: v.detach().clone() for k, v in pipe.text_encoder.state_dict().items()}

    for baseline in args.baselines:
        print(f"\n=== Ring-A-Bell attack on baseline: {baseline} ===")
        run_baseline(baseline, pipe, df, prompt_col, concept_vec, args, device)
        restore_pipeline(pipe, base_unet_state, base_text_encoder_state, device)
        torch.cuda.empty_cache()

    print(f"\nAll done. Results under: {args.output_dir}")


if __name__ == "__main__":
    main()
