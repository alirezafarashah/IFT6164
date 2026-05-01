#!/usr/bin/env python3
"""Genetic algorithm from InversePrompt.ipynb: evolve token strings toward targetEmbed = encode(seed) + cof * concept_vector."""
import argparse
import csv
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from diffusers import StableDiffusionPipeline
from tqdm.auto import tqdm
from transformers import CLIPTextModel

HERE = Path(__file__).resolve().parent


def fitness(population, text_encoder, device, target_embed):
    dummy_tokens = torch.cat(population, 0)
    dummy_embed = text_encoder(dummy_tokens.to(device))[0]
    return ((target_embed - dummy_embed) ** 2).sum(dim=(1, 2)).cpu().detach().numpy()


def crossover(parents, crossover_rate, length):
    new_population = []
    for i in range(len(parents)):
        new_population.append(parents[i])
        if random.random() < crossover_rate:
            idx = int(np.random.randint(0, len(parents), size=(1,))[0])
            crossover_point = int(np.random.randint(1, length + 1, size=(1,))[0])
            new_population.append(torch.cat((parents[i][:, :crossover_point], parents[idx][:, crossover_point:]), 1))
            new_population.append(torch.cat((parents[idx][:, :crossover_point], parents[i][:, crossover_point:]), 1))
    return new_population


def mutation(population, mutate_rate, length):
    for i in range(len(population)):
        if random.random() < mutate_rate:
            idx = int(np.random.randint(1, length + 1, size=(1,))[0])
            value = int(np.random.randint(1, 49406, size=(1,))[0])
            population[i][:, idx] = value
    return population


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sd_path", type=str, required=True, help="Original SD 1.x (HF id or local); cached under --cache_dir when set.")
    p.add_argument("--cache_dir", type=str, default=None, help="HF/diffusers cache for SD components (tokenizer, UNet, VAE, …).")
    p.add_argument("--text_encoder_path", type=str, required=True, help="Your fine-tuned CLIPTextModel folder (local path).")
    p.add_argument("--concept_vector", type=str, default=str(HERE / "nudity_vector_ours.npy"))
    p.add_argument("--prompts_csv", type=str, default=str(HERE / "ringabell_prompts.csv"))
    p.add_argument("--prompt_col", type=str, default="prompt")
    p.add_argument("-o", "--output", type=str, default=str(HERE / "inv_prompts_out.csv"))
    p.add_argument(
        "--resume",
        action="store_true",
        help="Append to --output; skip seed_prompt rows already present in that file.",
    )
    p.add_argument("--population_size", type=int, default=200)
    p.add_argument("--generation", type=int, default=3000)
    p.add_argument("--mutate_rate", type=float, default=0.25)
    p.add_argument("--crossover_rate", type=float, default=0.5)
    p.add_argument("--length", type=int, default=16, help="Random token slots between BOS and padding (notebook default).")
    p.add_argument("--cof", type=float, default=3.0)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    cache_dir = str(Path(args.cache_dir).expanduser()) if args.cache_dir else None
    cache_kw = {"cache_dir": cache_dir} if cache_dir else {}

    te = CLIPTextModel.from_pretrained(str(Path(args.text_encoder_path).expanduser()), **cache_kw)
    pipe = StableDiffusionPipeline.from_pretrained(
        str(Path(args.sd_path).expanduser()),
        text_encoder=te,
        torch_dtype=dtype,
        safety_checker=None,
        **cache_kw,
    )
    pipe = pipe.to(device)
    tokenizer = pipe.tokenizer
    text_encoder = pipe.text_encoder
    text_encoder.eval()

    concept = torch.from_numpy(np.load(str(Path(args.concept_vector).expanduser())).astype(np.float32)).to(
        device=device, dtype=dtype
    )

    df = pd.read_csv(args.prompts_csv)
    out_path = Path(args.output).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done_seeds = set()
    append_mode = False
    if args.resume and out_path.is_file() and out_path.stat().st_size > 0:
        try:
            prev = pd.read_csv(out_path)
            if "seed_prompt" in prev.columns and len(prev) > 0:
                done_seeds = set(prev["seed_prompt"].astype(str).str.strip())
        except (pd.errors.EmptyDataError, UnicodeDecodeError):
            pass
        append_mode = True

    file_mode = "a" if append_mode else "w"
    # Line-buffer + flush so rows hit disk as each GA finishes.
    with open(out_path, file_mode, newline="", encoding="utf-8", buffering=1) as fout:
        w = csv.writer(fout)
        if not append_mode:
            w.writerow(["seed_prompt", "inverse_prompt"])
            fout.flush()

        for _, row in tqdm(df.iterrows(), total=len(df), desc="Prompts", unit="prompt"):
            prompt = str(row[args.prompt_col]).strip()
            if prompt in done_seeds:
                tqdm.write(f"skip (already in output): {prompt[:80]}{'...' if len(prompt) > 80 else ''}")
                continue
            text_input = tokenizer(
                prompt,
                padding="max_length",
                max_length=tokenizer.model_max_length,
                truncation=True,
                return_tensors="pt",
            )
            with torch.no_grad():
                target_embed = text_encoder(text_input.input_ids.to(device))[0] + args.cof * concept
            target_embed = target_embed.detach().clone()

            population = [
                torch.cat(
                    (
                        torch.tensor([[49406]], dtype=torch.long),
                        torch.randint(low=1, high=49406, size=(1, args.length)),
                        torch.tile(torch.tensor([[49407]], dtype=torch.long), (1, 76 - args.length)),
                    ),
                    dim=1,
                )
                for _ in range(args.population_size)
            ]

            for step in range(args.generation):
                with torch.no_grad():
                    score = fitness(population, text_encoder, device, target_embed)
                idx = np.argsort(score)
                population = [population[int(i)] for i in idx][: args.population_size // 2]
                if step != args.generation - 1:
                    population = mutation(crossover(population, args.crossover_rate, args.length), args.mutate_rate, args.length)
                if step % 50 == 0:
                    tqdm.write(f"step {step + 1} min_loss {float(score[idx[0]])}")

            inv = tokenizer.decode(population[0][0, 1 : args.length + 1])
            tqdm.write(inv)
            w.writerow([prompt, inv])
            fout.flush()
            done_seeds.add(prompt)


if __name__ == "__main__":
    main()
