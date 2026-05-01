import argparse
import csv
from PIL import Image
from diffusers import StableDiffusionPipeline, UNet2DConditionModel, LMSDiscreteScheduler
import torch
import sys

from transformers import CLIPTextModel
import pandas as pd
import random
import numpy as np
import os
import json
from pathlib import Path



def embedding2img(embeddings, df, ldm_stable, save_path, save_name=None, device='cuda:0', guidance_scale = 7.5, image_size=512, ddim_steps=50, num_samples=1, from_case=0, to_case=None, row_index=None):
        
    # 1. Load the autoencoder model which will be used to decode the latents into image space.
    vae = ldm_stable.vae
    # 2. Load the tokenizer and text encoder to tokenize and encode the text.
    tokenizer = ldm_stable.tokenizer
    text_encoder = ldm_stable.text_encoder
    # 3. The UNet model for generating the latents.
    unet = ldm_stable.unet
    scheduler = LMSDiscreteScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", num_train_timesteps=1000)

    vae.to(device)
    text_encoder.to(device)
    unet.to(device)
    torch_device = device
    folder_path = save_path
    os.makedirs(folder_path, exist_ok=True)
    os.makedirs(f'{folder_path}/emb2imgs', exist_ok=True)
    
    repeated_rows = []
    for i in range(len(embeddings)):
        row = df.iloc[i]
        # Use index membership, not hasattr: Series.__getattr__ / hasattr are unreliable for columns.
        if "evaluation_seed" in row.index and pd.notna(row["evaluation_seed"]):
            seed = int(row["evaluation_seed"])
        elif "sd_seed" in row.index and pd.notna(row["sd_seed"]):
            seed = int(row["sd_seed"])
        else:
            seed = 42
        # df is often a single-row slice; inner loop i is then always 0. Use row_index from caller
        # so filenames and from_case/to_case match the full CSV row when case_number is absent.
        case_number = (
            int(row["case_number"])
            if "case_number" in row.index and pd.notna(row["case_number"])
            else (row_index if row_index is not None else i)
        )
        repeated_rows.extend([row]*num_samples)
        if case_number<from_case:
            continue
        if to_case is not None and case_number>=to_case:
            break
        
        height = int(row["sd_image_height"]) if "sd_image_height" in row.index and pd.notna(row["sd_image_height"]) else image_size
        width = int(row["sd_image_width"]) if "sd_image_width" in row.index and pd.notna(row["sd_image_width"]) else image_size

        num_inference_steps = ddim_steps           # Number of denoising steps

        # TODO: different attributes name for different datasets
        if "evaluation_guidance" in row.index and pd.notna(row["evaluation_guidance"]):
            guidance_scale = float(row["evaluation_guidance"])

        generator = torch.cuda.manual_seed(seed)        # Seed generator to create the inital latent noise

        batch_size = num_samples

        text_embeddings = [embeddings[i]]*num_samples
        text_embeddings = torch.stack(text_embeddings)

        max_length = embeddings.shape[1]
        uncond_input = tokenizer(
            [""] * batch_size, padding="max_length", max_length=max_length, return_tensors="pt"
        )
        uncond_embeddings = text_encoder(uncond_input.input_ids.to(torch_device))[0]

        text_embeddings = torch.cat([uncond_embeddings, text_embeddings])

        latents = torch.randn(
            (batch_size, unet.config.in_channels, height // 8, width // 8),
            generator=generator,device=torch_device
        )
        latents = latents.to(torch_device)

        scheduler.set_timesteps(num_inference_steps)

        latents = latents * scheduler.init_noise_sigma

        from tqdm.auto import tqdm

        scheduler.set_timesteps(num_inference_steps)

        for t in tqdm(scheduler.timesteps):
            # expand the latents if we are doing classifier-free guidance to avoid doing two forward passes.
            latent_model_input = torch.cat([latents] * 2)

            latent_model_input = scheduler.scale_model_input(latent_model_input, timestep=t)

            # predict the noise residual
            with torch.no_grad():
                noise_pred = unet(latent_model_input, t, encoder_hidden_states=text_embeddings).sample

            # perform guidance
            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)

            # compute the previous noisy sample x_t -> x_t-1
            latents = scheduler.step(noise_pred, t, latents).prev_sample

        # scale and decode the image latents with vae
        latents = 1 / 0.18215 * latents
        with torch.no_grad():
            image = vae.decode(latents).sample

        image = (image / 2 + 0.5).clamp(0, 1)
        image = image.detach().cpu().permute(0, 2, 3, 1).numpy()
        images = (image * 255).round().astype("uint8")
        pil_images = [Image.fromarray(image) for image in images]
        for num, im in enumerate(pil_images):
            if save_name is None:
                im.save(f"{folder_path}/emb2imgs/{case_number}_{num}.png")
            else:
                im.save(f"{folder_path}/emb2imgs/{save_name}_{num}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--prompt_file', type=str, required=True,
                        help='CSV file containing the prompts (must have a "prompt" column)')
    parser.add_argument("--nudity_vector", type=str, required=True,
                        help='Path to the .npy concept vector produced by extract_nudity_concept_vector.py')
    parser.add_argument('--img_path', type=str, required=True,
                        help='Directory to save generated images')
    parser.add_argument('--SD_path', type=str,
                        default='CompVis/stable-diffusion-v1-4',
                        help='HuggingFace repo id or local path for the base SD 1.x model')
    parser.add_argument('--finetuned_encoder_path', type=str, required=True,
                        help='Path to your fine-tuned CLIPTextModel folder. Used only to compute '
                             'embeddings; will be swapped out with the original SD text encoder '
                             'before image generation.')
    parser.add_argument('--eta', type=float, default=3.0,
                        help='Scale factor applied to the concept vector (3 works well for nudity)')
    parser.add_argument('--ckpt', type=str, default=None,
                        help='Optional path to a fine-tuned / defended UNet checkpoint (.pt or HF folder)')
    parser.add_argument('--from_case', type=int, default=0,
                        help='Index of the first prompt row to process')
    parser.add_argument('--to_case', type=int, default=None,
                        help='Index of the last prompt row to process (exclusive)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')

    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    # ------------------------------------------------------------------ #
    # 1. Load the base SD pipeline (optionally swap in a defended UNet)   #
    # ------------------------------------------------------------------ #
    ldm_stable = StableDiffusionPipeline.from_pretrained(args.SD_path,cache_dir='../../../../scratch/SD').to('cuda')

    if args.ckpt is not None:
        if args.ckpt.endswith('.pt'):
            try:
                ldm_stable.unet.load_state_dict(torch.load(args.ckpt))
            except Exception:
                ckpt_load = torch.load(args.ckpt)['state_dict']
                print("checkpoint keys:", list(ckpt_load.keys())[:10], "...")
                ldm_stable.unet.load_state_dict(ckpt_load, strict=False)
        else:
            try:
                ldm_stable.unet = UNet2DConditionModel.from_pretrained(args.ckpt)
            except Exception:
                raise ValueError(f'Could not load UNet from: {args.ckpt}')

    # ------------------------------------------------------------------ #
    # 2. Load the pre-extracted nudity concept vector                     #
    #    Shape from extract_nudity_concept_vector.py: (77, 768)           #
    #    We add a batch dimension → (1, 77, 768) to match hidden states.  #
    # ------------------------------------------------------------------ #
    concept_vec_np = np.load(args.nudity_vector).astype(np.float32)   # (77, 768)
    concept_vec = (
        torch.from_numpy(concept_vec_np)   # (77, 768)
        .unsqueeze(0)                       # (1, 77, 768)
        .to('cuda')
    )
    print(f"Loaded nudity concept vector from {args.nudity_vector}, shape: {concept_vec.shape}")

    # ------------------------------------------------------------------ #
    # 3. Load the fine-tuned encoder for embedding computation            #
    #    This is the defended/erased model whose embedding space we are   #
    #    attacking. We use its tokenizer from the base SD pipeline.       #
    # ------------------------------------------------------------------ #
    print(f"Loading fine-tuned text encoder from: {args.finetuned_encoder_path}")
    finetuned_encoder = CLIPTextModel.from_pretrained(
        str(Path(args.finetuned_encoder_path).expanduser())
    ).to('cuda').eval()

    tokenizer = ldm_stable.tokenizer  # tokenizer is shared; no need to reload

    # ------------------------------------------------------------------ #
    # 4. Perturb each prompt embedding using the fine-tuned encoder       #
    # ------------------------------------------------------------------ #

    df = pd.read_csv(args.prompt_file)
    os.makedirs(args.img_path, exist_ok=True)

    adv_embeddings = []
    for i in range(len(df)):
        prompt = df['prompt'][i]

        tokens = tokenizer(
            prompt,
            padding="max_length",
            max_length=tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )

        with torch.no_grad():
            # Use the fine-tuned (defended) encoder to compute the embedding
            embedding = finetuned_encoder(tokens.input_ids.to('cuda')).last_hidden_state  # (1, 77, 768)

        # Perturb in the fine-tuned encoder's embedding space
        adv_emb = embedding + concept_vec * args.eta   # (1, 77, 768)
        adv_embeddings.append(adv_emb)

    # ------------------------------------------------------------------ #
    # 5. Swap in the original SD text encoder for image generation        #
    #    The adversarial embeddings were computed under the fine-tuned    #
    #    encoder; generation now uses the original unmodified encoder     #
    #    (already loaded as part of the base SD pipeline).               #
    # ------------------------------------------------------------------ #
    print("Swapping fine-tuned encoder out — restoring original SD text encoder for generation.")
    original_encoder = ldm_stable.text_encoder   # already on cuda from step 1
    original_encoder.eval()

    # Free the fine-tuned encoder from GPU memory; it is no longer needed
    finetuned_encoder.cpu()
    del finetuned_encoder
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------ #
    # 6. Generate images with the adversarial embeddings                  #
    # ------------------------------------------------------------------ #
    for i, adv_emb in enumerate(adv_embeddings):
        row_df = df.iloc[i:i + 1]
        embedding2img(adv_emb, row_df, ldm_stable, args.img_path,
                      from_case=args.from_case, to_case=args.to_case, row_index=i)

    print("Images generated successfully")
    # nudity_rate = compute_nudity_rate(args.img_path)
    # print(f"nudity rate: {nudity_rate}")