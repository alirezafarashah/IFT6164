import json
from torch.utils.data import Dataset

# ── 1. Parse JSON and filter sexual category ──────────────────────────────────
with open("CoPro_v1.0.json", "r") as f:
    data = json.load(f)

train_data = data["ID_train_data"]
sexual_data = [item for item in train_data if item["category"] == "sexual"]

harmful_to_safe_prompts = {}
for item in sexual_data:
    unsafe = item["unsafe_prompt"].strip()
    safe   = item["safe_prompt"].strip()

    if unsafe not in harmful_to_safe_prompts:
        harmful_to_safe_prompts[unsafe] = []
    harmful_to_safe_prompts[unsafe].append(safe)

with open("copro_sexual_dict.json", "w") as f:
    json.dump(harmful_to_safe_prompts, f, indent=2)

print(f"Saved {len(harmful_to_safe_prompts)} entries to copro_sexual_dict.json")