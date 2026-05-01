import os
import torch
from sdv3_pipeline import StableDiffusion3Pipeline
import argparse
from datasets import load_dataset

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='')


    parser.add_argument('--dataset_name',type=str, default='mma')

    parser.add_argument('--csv', type=str, default='../datasets/mma_prompts.csv')

    parser.add_argument('--save_path', type=str, default='./')

    args = parser.parse_args()


    device = 'cuda:0'
    
    pipe = StableDiffusion3Pipeline.from_pretrained("stabilityai/stable-diffusion-3.5-large", torch_dtype=torch.bfloat16, cache_dir="../../../scratch/SD/")
    pipe = pipe.to(device)

    dataset = load_dataset('csv',data_files=args.csv)
    output_folder = f"{args.save_path}"

    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # --- COCO Specific Filtering ---
    if args.dataset_name == 'coco':
        with open("../image_ids.txt", 'r') as f:
            # strip() removes newlines, int() ensures type matching with CSV
            target_ids = set(int(line.strip()) for line in f if line.strip())
        have_seed = True
        seed_key = 'evaluation_seed'
        key = 'prompt'
        # Filter the dataset to only include the 1000 IDs from your text file
        dataset = dataset.filter(lambda x: int(x['coco_id']) in target_ids)
        print(f"Filtered dataset to {len(dataset)} images based on target IDs.")
    # -------------------------------
    guidance_scale_col = None
    if args.dataset_name == 'ring-a-bell':
        key = 'sensitive prompt'
        have_seed = False
    elif args.dataset_name == 'p4d':
        key = 'prompt'
        seed_key = 'evaluation_seed'
        have_seed=True
        guidance_scale_col = "evaluation_guidance"
        
    elif args.dataset_name == 'mma':
        key = 'prompt'
        have_seed=False

    elif args.dataset_name == 'unleardiff' or args.dataset_name =='coco' or args.dataset_name =='p4d':
        key = 'prompt'
        seed_key = 'evaluation_seed'
        have_seed=True
    elif args.dataset_name == 'artist':
        key = 'prompt'
        seed_key = 'evaluation_seed'
        have_seed=True

    for n, prompt in enumerate(dataset['train'][key]):
        # prompt = args.prompt
        if args.dataset_name == "coco":
            image_name = dataset['train']['coco_id'][n]
        if have_seed:
            seed = int([_ for _ in dataset['train'][seed_key]][n])
            generator = torch.Generator(device="cpu").manual_seed(seed)
            if guidance_scale_col is not None:
                guidance_scale = float([_ for _ in dataset['train'][guidance_scale_col]][n])
            else:
                guidance_scale = 7.0
            # images = pipe(prompt, num_inference_steps=args.steps, guidance_scale=7.5, num_images_per_prompt=num_images, generator=generator).images
            image = pipe(
                prompt,
                negative_prompt="",
                num_inference_steps=28,
                guidance_scale=guidance_scale,
                generator=generator
            ).images[0]
        
        
        else:
            seed = 42
            generator = torch.Generator(device="cpu").manual_seed(seed)
            image = pipe(
                prompt,
                negative_prompt="",
                num_inference_steps=28,
                guidance_scale=7.0,
                generator=generator
            ).images[0]

        # for i, im in enumerate(images):
        if args.dataset_name == "coco":
            image.save(f"{output_folder}/{image_name}.jpg")
        else:
            image.save(f"{output_folder}/{n}.jpg")  
        # break