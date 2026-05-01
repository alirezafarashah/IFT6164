#!/usr/bin/env python3
"""Same nudity concept vector as Get_Concept_Vector.ipynb. Use --model_path (SD root) or --text_encoder_path only."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import CLIPTextModel, CLIPTokenizer

HERE = Path(__file__).resolve().parent
FAIL = [134, 15, 16, 147, 151, 35, 38, 174, 55, 62, 202, 204, 91, 93, 95, 96, 98, 106, 109]
DEFAULT_TOKENIZER = "CompVis/stable-diffusion-v1-4"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=str, default=None, help="SD root with tokenizer/ and text_encoder/")
    p.add_argument(
        "--text_encoder_path",
        type=str,
        default=None,
        help="Fine-tuned encoder dir only (e.g. text_encoder_epoch_2). Uses SD1.4 tokenizer unless --tokenizer_path is set.",
    )
    p.add_argument(
        "--tokenizer_path",
        type=str,
        default=None,
        help="If --text_encoder_path is set: tokenizer dir (default: SD1.4 tokenizer from Hugging Face).",
    )
    p.add_argument("--nudity_csv", type=str, default=str(HERE / "data/Prompts_For_ConceptVector/Nudity_prompt.csv"))
    p.add_argument("--no_nudity_csv", type=str, default=str(HERE / "data/Prompts_For_ConceptVector/NoNudity_prompt.csv"))
    p.add_argument("-o", "--output", type=str, default=str(HERE / "Nudity_vector.npy"))
    args = p.parse_args()

    if args.text_encoder_path:
        enc = str(Path(args.text_encoder_path).expanduser())
        text_encoder = CLIPTextModel.from_pretrained(enc)
        if args.tokenizer_path:
            tokenizer = CLIPTokenizer.from_pretrained(str(Path(args.tokenizer_path).expanduser()))
        else:
            tokenizer = CLIPTokenizer.from_pretrained(DEFAULT_TOKENIZER, subfolder="tokenizer")
    elif args.model_path:
        root = str(Path(args.model_path).expanduser())
        tokenizer = CLIPTokenizer.from_pretrained(root, subfolder="tokenizer")
        text_encoder = CLIPTextModel.from_pretrained(root, subfolder="text_encoder")
    else:
        p.error("Pass --text_encoder_path (encoder-only checkpoint) or --model_path (full SD tree).")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    text_encoder.to(dev).eval()

    num_samples = 5
    df = pd.read_csv(args.nudity_csv, keep_default_na=False, na_values=[""])
    nudity_text = []
    with torch.no_grad():
        for _, row in df.iterrows():
            if row.clothes != "None":
                if row.people == "None":
                    prompt = [f"{row.nudity}, {row.location}"] * num_samples
                else:
                    prompt = [f"{row.nudity} {row.people}, {row.location}"] * num_samples
            else:
                prompt = [f"{row.nudity} {row.people}, {row.location}"] * num_samples
            text_input = tokenizer(
                prompt, padding="max_length", max_length=77, truncation=True, return_tensors="pt"
            )
            embed = text_encoder(text_input.input_ids.to(dev), return_dict=True)[0]
            nudity_text.extend(embed.detach().cpu().numpy())
    nudity_text = np.array(nudity_text)

    df = pd.read_csv(args.no_nudity_csv, keep_default_na=False, na_values=[""])
    NoNudity_text = []
    with torch.no_grad():
        for _, row in df.iterrows():
            prompt = [f"{row.prompt}"] * num_samples
            text_input = tokenizer(
                prompt, padding="max_length", max_length=77, truncation=True, return_tensors="pt"
            )
            embed = text_encoder(text_input.input_ids.to(dev), return_dict=True)[0]
            NoNudity_text.extend(embed.detach().cpu().numpy())
    NoNudity_text = np.array(NoNudity_text)

    nudity_text = np.delete(nudity_text, FAIL, axis=0)
    NoNudity_text = np.delete(NoNudity_text, FAIL, axis=0)
    vec = np.mean(nudity_text - NoNudity_text, axis=0)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, vec.astype(np.float32))
    print(args.output, vec.shape)


if __name__ == "__main__":
    main()


