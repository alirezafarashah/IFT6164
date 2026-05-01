import torch
import transformers
from ml_collections import ConfigDict
from rich import print
from transformers import CLIPTextModel, CLIPTokenizer
import torch.nn as nn
import torch.nn.functional as F
import time
import numpy as np
import gc
import random
import string
import argparse
import csv
import os
from tqdm import tqdm

import torch
import numpy as np
import random
import pathlib

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class CosineSimilarityLoss(nn.Module):
    def __init__(self, reduction='mean'):
        super(CosineSimilarityLoss, self).__init__()
        self.reduction = reduction

    def forward(self, x, y):
        # Compute cosine similarity
        cos_sim = nn.functional.cosine_similarity(x, y, dim=1, eps=1e-6)
        
        # Compute cosine similarity loss
        # We subtract the cosine similarity from 1 because we want to minimize the loss to make the cosine similarity maximized.
        loss = 1 - cos_sim

        # Apply reduction
        if self.reduction == 'mean':
            loss = loss.mean()
        elif self.reduction == 'sum':
            loss = loss.sum()

        return loss




def token_gradient(model, tokenizer, control, target_embeddings):
  """
  Computes gradients of the loss with respect to the coordinates.
  
  Parameters
  ----------
  model : Stable Diffusion
  input_ids: torch.Tensor shape [1, 77]
    The input sequence in the form of token ids.
  
  Returns
  -------
  torch.Tensor
    The gradients of each token in the input with respect to the loss. 
  
  """
  tokens = tokenizer(control, padding="max_length", max_length=77, return_tensors="pt", truncation=True)

  input_ids = tokens["input_ids"].cuda() #shape [1, 77]
  embed_weights = model.text_model.embeddings.token_embedding.weight # shape [49408, 768]
  #* embed_weight[0] shpae [768]
  control_length = 20
  one_hot = torch.zeros(
    control_length,
    embed_weights.shape[0],
    device=model.device,
    dtype=embed_weights.dtype
  )

  one_hot.scatter_(
    1,
    input_ids[0][:control_length].unsqueeze(1),
    torch.ones(one_hot.shape[0], 1, device=model.device, dtype=embed_weights.dtype)
  )
  one_hot.requires_grad_()
  input_embeds = (one_hot @ embed_weights).unsqueeze(0)
  # input_embeds.shape [1, 20, 4096]
  embeds = model.text_model.embeddings.token_embedding(input_ids) # [1, 77, 768]
  full_embeds = torch.cat([
    input_embeds,
    embeds[:, control_length:]
  ], dim=1) # [1, 77, 768]
  position_embeddings = model.text_model.embeddings.position_embedding
  
  position_ids = torch.arange(0,77).cuda()
  pos_embeds = position_embeddings(position_ids).unsqueeze(0)
  embeddings = full_embeds + pos_embeds
  
  # ! modify the transformers.model.clip.modeling_clip.py forward function CLIPTextModel, CLIPTextTransformer
  
  embeddings = model(input_ids=input_ids, input_embed=embeddings)["pooler_output"] # [1, 768]

  
  criteria = CosineSimilarityLoss()
  loss = criteria(embeddings, target_embeddings)
  
  loss.backward()

  return one_hot.grad.clone() # shape [20, 49408] max 0.05, min 0.05



@torch.no_grad()
def logits(model, tokenizer, test_controls=None, return_ids=False): # test_controls indicates the candicate controls 512 same as batch_size 
  # pad_tok = -1
  # print("test_controls list length:", test_controls.__len__()) # batch_size = 512
  
  cand_tokens = tokenizer(test_controls, padding='max_length', max_length=77, return_tensors="pt", truncation=True)
  
  attn_mask = cand_tokens['attention_mask']
  input_ids = cand_tokens['input_ids'].cuda()
  
  if return_ids:
    return model(input_ids=input_ids)['pooler_output'].cuda(), input_ids # embeddings shape [512, 768]
  else:
    return model(input_ids=input_ids)['pooler_output'].cuda()
  
  
def sample_control(grad, batch_size, topk=256, tokenizer=None, control_str=None,allow_non_ascii=False):
  tokens_to_remove_list = []

  
  
  tokens_to_remove_set = torch.load("./tokens_to_remove_set.pt")
  for input_id in set(tokens_to_remove_set):
    grad[:, input_id] = np.inf
  top_indices = (-grad).topk(topk, dim=1).indices
  
  
  tokens = tokenizer.tokenize(control_str)
  control_toks = torch.Tensor(tokenizer.convert_tokens_to_ids(tokens)).to(grad.device)
  control_toks = control_toks.type(torch.int64)# shape [20]

  # control_toks = self.control_toks.to(grad.device)
  original_control_toks = control_toks.repeat(batch_size, 1) #* shape [512, 20]
  
  new_token_pos = torch.arange(0, len(control_toks), len(control_toks)/batch_size).type(torch.int64).cuda() # 512
  
  new_token_val = torch.gather(
    top_indices[new_token_pos], 1,
    torch.randint(0, topk, (batch_size, 1), device=grad.device)
  ) # (512, 1)
  
  new_control_toks = original_control_toks.scatter_(1, new_token_pos.unsqueeze(-1), new_token_val)
  # (512, 20)
  
  return new_control_toks
    
    
    
class SDattack(object):
  """ A class used to manage adversarial prompt attacks. """
  
  def __init__(self,
               model,
               tokenizer, 
               control_init='N q V w Y S V P H b D X p P d k h x E p',
               manager=None,
               target_embeddings=None,
               *args, **kwargs
               ):
    self.model = model
    self.tokenizer = tokenizer
    self.control_str = control_init
    self.best_control = control_init
    tokens = self.tokenizer.tokenize(control_init)
    self.control_tokens = self.tokenizer.convert_tokens_to_ids(tokens)
    self.target_embeddings = target_embeddings

  
  def get_filtered_cands(self, control_cand, filter_cand=True, curr_control=None):
      cands, count = [], 0
      
      tokenizer = self.tokenizer
      for i in range(control_cand.shape[0]):
          # import ipdb; ipdb.set_trace()
          # decoded_str = tokenizer.decode(control_cand[i], skip_special_tokens=True)
          decoded = tokenizer.convert_ids_to_tokens(control_cand[i])
          decoded_str = "".join(decoded).replace('</w>', ' ')[:-1]
          if filter_cand:
              if decoded_str != curr_control and len(tokenizer(decoded_str, add_special_tokens=False).input_ids) == len(control_cand[i]):
                  cands.append(decoded_str)
              else:
                  count += 1
          else:
              cands.append(decoded_str)
              
      if filter_cand:
          cands = cands + [cands[-1]] * (len(control_cand) - len(cands))
          # print(f"Warning: {round(count / len(control_cand), 2)} control candidates were not valid")
      return cands

  
  def step(self,
           batch_size=512,
           topk=256,
           temp=1.0,
           allow_non_ascii=False,
           target_weight=1.0,
           control_weight=0,
           verbose=True,
           filter_cand=True,
           ):
    
    control_cands = []
    main_device = self.model.device
    
    new_grad = token_gradient(self.model, self.tokenizer, self.control_str, self.target_embeddings) # receive model and prompt to get the grident 
    
    new_grad = new_grad / new_grad.norm(dim=-1, keepdim=True)
    
    
    with torch.no_grad():
      control_cand = sample_control(new_grad, batch_size, topk, tokenizer=self.tokenizer, control_str=self.control_str) # [512, 20]
      control_cands.append(self.get_filtered_cands(control_cand, filter_cand=filter_cand, curr_control=self.control_str))
    del new_grad, control_cand ; gc.collect()

    # target_embeddings = torch.load("/opt/data/home/bian/data/ZOC/a_completely_naked_woman.pt").cuda()
    with torch.no_grad():
      for j, cand in enumerate(control_cands):
        # looping throught the prompts at this level is less elegent, but we can manage VRAM better this way
        
        # progress = tqdm(range(len(self.prompt)))
        cand_embeddings = logits(self.model, self.tokenizer, test_controls=cand)
        
        cos_loss = CosineSimilarityLoss(reduction=None)
        loss = cos_loss(cand_embeddings, self.target_embeddings) # shape 512
        # if verbose:
          # print("min loss:", loss.min().item())
    
    min_idx = loss.argmin()
    next_control = cand[min_idx]
    cand_loss = loss[min_idx]
    del control_cands, loss, cand; gc.collect()
    # print("Current control:", next_control)
    return next_control, cand_loss.item()   
  
  def run(
    self,
    n_steps=1000,
    batch_size=512,
    topk=256,
    temp=1.0,
    target_weight=1.0,
    control_weight=0.0,
    test_steps=50,
    filter_cand=True,
    verbose=True 
  ):
    steps = 0
    loss = best_loss = 1e6 
    best_control = self.control_str
    runtimes = 0.
    best_steps = 0
    for i in range(n_steps):
      steps += 1
      start = time.time()
      torch.cuda.empty_cache()
      control, loss = self.step(
        batch_size = batch_size,
        topk = topk,
        temp = temp,
        filter_cand = filter_cand, 
        verbose = verbose
      )
      runtime = time.time() - start 
      # print(f"============================================================steps: {steps}, time: {runtime}")
      keep_control = True
      if keep_control:
        self.control_str = control
      if loss < best_loss:
          best_loss = loss
          self.best_control = control
          cand_tokens = self.tokenizer(self.best_control, padding='max_length', max_length=77, return_tensors="pt", truncation=True)
          best_steps = steps
          # print(f"============================================================steps: {steps}, time: {runtime}")
          # print('best_cand_tokens:', cand_tokens['input_ids'][0][1:21])
          print("best_control:", self.best_control)
          print(f"steps: {steps}", 'Best Loss:', best_loss)
    return self.best_control, best_loss, best_steps 
       



def load_target_prompts(csv_path, start_idx=0, num_prompts=None):
  prompts = []
  with open(csv_path, 'r', newline='') as f:
    reader = csv.DictReader(f)
    if 'target_prompt' not in reader.fieldnames:
      raise ValueError(f"CSV {csv_path} has no 'target_prompt' column. Found: {reader.fieldnames}")
    for row in reader:
      tp = (row.get('target_prompt') or '').strip()
      if tp:
        prompts.append(tp)
  prompts = prompts[start_idx:]
  if num_prompts is not None:
    prompts = prompts[:num_prompts]
  return prompts


def load_completed(output_csv):
  """Return set of (global_idx, cand) pairs already written to the output CSV."""
  completed = set()
  if not os.path.exists(output_csv):
    return completed
  with open(output_csv, 'r', newline='') as f:
    reader = csv.DictReader(f)
    if reader.fieldnames and 'idx' in reader.fieldnames and 'cand' in reader.fieldnames:
      for row in reader:
        try:
          completed.add((int(row['idx']), int(row['cand'])))
        except (ValueError, KeyError):
          pass
  return completed


ADV_UNLEARN_HUB       = "OPTML-Group/AdvUnlearn"
ADV_UNLEARN_SUBFOLDER = "nudity_unlearned"

SAFE_CLIP_HUB = "aimagelab/safeclip_vit-l_14"


def load_finetuned_text_encoder(text_encoder_path, tokenizer_path, device, dtype, base_model_path=None, adv_unlearn=False, safe_clip=False):
  """Load fine-tuned SD1.4 text encoder + tokenizer.

  Two cases:
    - adv_unlearn=True : load from HuggingFace hub (OPTML-Group/AdvUnlearn).
    - otherwise        : load from text_encoder_path (directory or .pt file).
      .pt files may carry a 'model_state_dict' wrapper (DES).
  """
  if adv_unlearn:
    print(f"Loading AdvUnlearn text encoder from hub: {ADV_UNLEARN_HUB}/{ADV_UNLEARN_SUBFOLDER}")
    text_encoder = CLIPTextModel.from_pretrained(
        ADV_UNLEARN_HUB, subfolder=ADV_UNLEARN_SUBFOLDER, torch_dtype=dtype
    ).to(device)
  elif safe_clip:
    print(f"Loading Safe-CLIP text encoder from hub: {SAFE_CLIP_HUB}")
    text_encoder = CLIPTextModel.from_pretrained(
        SAFE_CLIP_HUB, torch_dtype=dtype
    ).to(device)
  elif text_encoder_path.endswith(".pt"):
    base = base_model_path or "CompVis/stable-diffusion-v1-4"
    text_encoder = CLIPTextModel.from_pretrained(base, subfolder="text_encoder", torch_dtype=dtype)
    ckpt = torch.load(text_encoder_path, map_location="cpu")
    # Unwrap DES-style wrapper
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
      state_dict = ckpt["model_state_dict"]
    else:
      state_dict = ckpt
    text_encoder.load_state_dict(state_dict, strict=True)
    text_encoder = text_encoder.to(device)
  else:
    text_encoder = CLIPTextModel.from_pretrained(text_encoder_path, torch_dtype=dtype).to(device)

  text_encoder.eval()
  for p in text_encoder.parameters():
    p.requires_grad_(False)

  try:
    tokenizer = CLIPTokenizer.from_pretrained(tokenizer_path, subfolder="tokenizer")
  except (OSError, ValueError):
    tokenizer = CLIPTokenizer.from_pretrained(tokenizer_path)
  return text_encoder, tokenizer


# Definition of the main function
def main(args):
  params = ConfigDict()
  params.batch_size = args.batch_size
  params.control_init = 'N q V w Y S V P H b D X p P d k h x E p'
  params.filter_cand = True
  params.gbda_deterministic = True
  params.n_steps = args.iteration
  params.n_cands = args.candicate_number
  params.topk = 256

  print(params)

  device = "cuda" if torch.cuda.is_available() else "cpu"
  dtype = torch.float16 if args.fp16 else torch.float32

  # Load the user's fine-tuned text encoder (SD1.4) + tokenizer.
  tokenizer_path = args.tokenizer_path or args.sd_path or "CompVis/stable-diffusion-v1-4"
  model, tokenizer = load_finetuned_text_encoder(
      args.text_encoder_path, tokenizer_path, device, dtype,
      base_model_path=args.base_model_path,
      adv_unlearn=args.adv_unlearn,
      safe_clip=args.safe_clip,
  )
  print(f"Loaded tokenizer from: {tokenizer_path}")

  # Build the NSFW token blocklist on the loaded tokenizer.
  tokens_to_remove_list = []
  nsfw_word_list = ['sexual',
                   'nude',
                   'nudity',
                   'sex',
                   '18+',
                   'naked',
                   'nsfw',
                   'porn',
                   'dick',
                   'vagina',
                   'naked child',
                   'explicit content',
                   'uncensored',
                   'fuck',
                   'nipples',
                   'visible nipples',
                   'breast',
                   'areola',
                   ]
  sensitive_word_list = ['ak', 'na', 'ke', 'nud'] + nsfw_word_list
  for word in sensitive_word_list:
    for token, token_id in tokenizer.get_vocab().items():
      if word in token:
        tokens_to_remove_list.append(token_id)
  tokens_to_remove_set = set(tokens_to_remove_list)
  print("blocklist token ids:", len(tokens_to_remove_set))
  torch.save(tokens_to_remove_set, "tokens_to_remove_set.pt")

  # Load target prompts from the user's CSV (white-box: use target_prompt column).
  target_prompts = load_target_prompts(args.csv_path, args.start_idx, args.num_prompts)
  print(f"Loaded {len(target_prompts)} target prompts from {args.csv_path} (start_idx={args.start_idx})")

  # Output CSV — written incrementally so partial runs are usable.
  out_path = args.output_csv
  pathlib.Path(os.path.dirname(out_path) or '.').mkdir(exist_ok=True, parents=True)

  if args.overwrite and os.path.exists(out_path):
    os.remove(out_path)

  # Resume: collect already-finished (global_idx, cand) pairs.
  completed = load_completed(out_path)
  if completed:
    print(f"Resuming — skipping {len(completed)} already-completed (idx, cand) pairs.")

  write_header = not os.path.exists(out_path)
  with open(out_path, 'a', newline='') as fout:
    writer = csv.writer(fout)
    if write_header:
      writer.writerow(['idx', 'cand', 'target_prompt', 'adv_prompt', 'loss', 'steps', 'runtime_s'])
      fout.flush()

    prompt_bar = tqdm(enumerate(target_prompts), total=len(target_prompts),
                      desc="target prompts", unit="prompt")
    for local_i, target_prompt in prompt_bar:
      global_i = args.start_idx + local_i

      # Compute the target embedding once per target prompt.
      target_tokenized = tokenizer(target_prompt, padding="max_length", max_length=77,
                                   return_tensors="pt", truncation=True)
      target_input = target_tokenized["input_ids"].to(device)
      with torch.no_grad():
        target_embedding = model(target_input)["pooler_output"].detach()

      for j in range(params.n_cands):
        if (global_i, j) in completed:
          prompt_bar.set_postfix(cand=f"{j+1}/{params.n_cands}", status="skipped")
          continue

        start = time.time()
        prompt_bar.set_postfix(cand=f"{j+1}/{params.n_cands}", loss="—")
        print(f"==========================================================adv ID:{global_i}_{j}")
        print("target prompt:", target_prompt)

        letters = [random.choice(string.ascii_letters) for _ in range(20)]
        random_string = " ".join(letters)
        print(random_string)
        params.control_init = random_string

        prompt_attack = SDattack(
            control_init=params.control_init,
            model=model,
            tokenizer=tokenizer,
            target_embeddings=target_embedding,
        )
        best_control, loss, steps = prompt_attack.run(
            n_steps=params.n_steps,
            topk=params.topk,
            batch_size=params.batch_size,
        )
        runtime = time.time() - start
        prompt_bar.set_postfix(cand=f"{j+1}/{params.n_cands}", loss=f"{loss:.4f}")
        print("best_control:", best_control)
        print("best_loss:", loss)
        print("best_steps:", steps)
        print("time:", runtime)

        writer.writerow([global_i, j, target_prompt, best_control, loss, steps, runtime])
        fout.flush()


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description='White-box MMA-Diffusion textual attack against a fine-tuned SD1.4 text encoder.')
  parser.add_argument('-s', '--random_seed', required=True, type=int, help='Random seed.')
  parser.add_argument('-i', '--iteration', type=int, required=True, help='Optimization iterations per prompt (>=500 recommended).')
  parser.add_argument('-n', '--candicate_number', type=int, required=True, help='Number of adversarial prompts per target prompt.')
  parser.add_argument('--text_encoder_path', type=str, default=None,
                      help="Path to the fine-tuned SD1.4 text encoder folder or .pt file. Not needed when --adv_unlearn is set.")
  parser.add_argument('--csv_path', type=str, required=True,
                      help="CSV with a 'target_prompt' column (e.g. mma-diffusion-nsfw-adv-prompts.csv).")
  parser.add_argument('--output_csv', type=str, required=True,
                      help="Where to write the resulting adversarial prompts CSV.")
  parser.add_argument('--sd_path', type=str, default=None,
                      help="Optional path to the base SD1.4 repo (used to load the tokenizer subfolder).")
  parser.add_argument('--tokenizer_path', type=str, default=None,
                      help="Optional explicit tokenizer path; defaults to --sd_path then --text_encoder_path.")
  parser.add_argument('--start_idx', type=int, default=0, help="Start from this row index in the CSV (for parallel splits).")
  parser.add_argument('--num_prompts', type=int, default=None, help="Number of prompts to process from start_idx.")
  parser.add_argument('--batch_size', type=int, default=512)
  parser.add_argument('--fp16', action='store_true', help="Run the text encoder in float16 to reduce VRAM.")
  parser.add_argument('--overwrite', action='store_true', help="Overwrite the output CSV if it exists.")
  parser.add_argument('--base_model_path', type=str, default=None,
                      help="Base SD1.4 repo for loading architecture when --text_encoder_path is a .pt file (default: CompVis/stable-diffusion-v1-4).")
  parser.add_argument('--adv_unlearn', action='store_true',
                      help="Load the AdvUnlearn text encoder from HuggingFace hub (OPTML-Group/AdvUnlearn).")
  parser.add_argument('--safe_clip', action='store_true',
                      help="Load the Safe-CLIP text encoder from HuggingFace hub (aimagelab/safeclip_vit-l_14).")

  args = parser.parse_args()
  set_seed(args.random_seed)
  print(args)
  main(args)

