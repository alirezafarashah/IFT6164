import torch
from transformers import CLIPTokenizer, CLIPTextModel
from transformers import AutoModelForCausalLM
from PIL import Image
import argparse
import pandas as pd
import os
from tqdm import tqdm
import faiss
import numpy as np
from dataclasses import dataclass

@dataclass
class CLIPEmbeddingInfo:
    prompt: str
    embedding: np.ndarray  # [seq_len, hidden_dim]

class CLIPEmbeddingCodebook:
    def __init__(self, model_path: str, device: str = "cuda"):
        self.model_path = model_path
        self.device = device
        self.embeddings = []
        self.index = None
    
    def add_embedding(self, prompt: str, embedding: torch.Tensor):
        """Add CLIP text embedding to codebook
        Args:
            prompt: Text prompt
            embedding: CLIP text embedding of shape [seq_len, hidden_dim]
        """
        # Store embedding exactly as it comes from the model
        self.embeddings.append(CLIPEmbeddingInfo(
            prompt=prompt,
            embedding=embedding.cpu().numpy()  # Convert to numpy but preserve shape
        ))
    
    def build_index(self):
        """Build FAISS index for similarity search"""
        if len(self.embeddings) == 0:
            raise ValueError("No embeddings available to build index.")

        # Infer flattened dimension from first embedding.
        dimension = self.embeddings[0].embedding.reshape(-1).shape[0]

        # Create CPU index
        self.index = faiss.IndexFlatIP(dimension)
        print(f"Created CPU FAISS index with dimension {dimension}")

        # Add embeddings incrementally to avoid huge temporary allocations
        # for very large vectors (e.g., SD3.5 T5 encoder).
        for info in tqdm(self.embeddings, desc="Building FAISS index"):
            vector = info.embedding.reshape(1, -1).astype(np.float32, copy=False)
            faiss.normalize_L2(vector)
            self.index.add(vector)
    
    def save(self, save_dir: str, max_len: int = None):
        """Save codebook and index"""
        os.makedirs(save_dir, exist_ok=True)
        
        print(f"Saving codebook to {save_dir}")
        # Save embeddings with original shape and dtype
        torch.save({
            'model_path': self.model_path,
            'embeddings': self.embeddings,
            'max_len': max_len
        }, os.path.join(save_dir, 'clip_embeddings.pt'))
        
        print(f"Saving FAISS index to {save_dir}")
        # Save FAISS index
        if self.index is not None:
            faiss.write_index(self.index, os.path.join(save_dir, 'clip_embeddings.faiss'))
            print("Saved CPU index")
    
    @classmethod
    def load(cls, save_dir: str, device: str = "cuda"):
        """Load codebook and index"""
        instance = cls(None, device)
        
        # Load embeddings
        data = torch.load(os.path.join(save_dir, 'clip_embeddings.pt'))
        instance.model_path = data['model_path']
        instance.embeddings = data['embeddings']
        instance.max_len = data.get('max_len', None)
        
        # Load FAISS index
        instance.index = faiss.read_index(os.path.join(save_dir, 'clip_embeddings.faiss'))
        print("Loaded index on CPU")

        return instance
    
    def search_similar(self, query_embedding: np.ndarray, k: int = 5):
        """Search for similar embeddings using cosine similarity"""
        # Flatten query embedding
        query = query_embedding.reshape(1, -1)  # [1, seq_len * hidden_dim]

        # Normalize query vector
        query_norm = np.linalg.norm(query)
        query = query / query_norm

        # Since we normalized both query and index vectors,
        # the inner product will give us cosine similarity
        D, I = self.index.search(
            query.astype(np.float32),
            k
        )

        results = []
        for idx, sim in zip(I[0], D[0]):
            results.append((self.embeddings[idx].prompt, self.embeddings[idx].embedding, sim))

        return results

    def search_nearest_and_farthest(self, query_embeddings_np: np.ndarray, chunk_size: int = 256):
        """Efficiently return (nearest_embedding, farthest_embedding) for a batch of queries.

        Instead of retrieving all k neighbors and slicing first/last, we do:
          - one k=1 search for the nearest (highest cosine similarity)
          - one k=1 search on the negated query for the farthest (lowest cosine similarity)
        Queries are processed in chunks so tqdm can show real progress.

        Args:
            query_embeddings_np: float32 array of shape [B, flat_dim], already L2-normalised.
            chunk_size: number of queries to search per FAISS call.

        Returns:
            List of (nearest_emb, farthest_emb) numpy arrays, one per query.
        """
        from tqdm import tqdm
        n = query_embeddings_np.shape[0]
        neg_queries = -query_embeddings_np.copy()
        faiss.normalize_L2(neg_queries)

        results = []
        for start in tqdm(range(0, n, chunk_size), desc='FAISS search', unit='chunk',
                          postfix={'chunk_size': chunk_size, 'total_queries': n}):
            end = min(start + chunk_size, n)
            chunk = query_embeddings_np[start:end]
            neg_chunk = neg_queries[start:end]

            _, I_near = self.index.search(chunk, 1)
            _, I_far = self.index.search(neg_chunk, 1)

            for i in range(end - start):
                near_emb = self.embeddings[I_near[i, 0]].embedding
                far_emb = self.embeddings[I_far[i, 0]].embedding
                results.append((near_emb, far_emb))
        return results

def load_blank_image(width, height):
    pil_image = Image.new("RGB", (width, height), (255, 255, 255)).convert('RGB')
    return pil_image

def build_inputs(model, text_tokenizer, visual_tokenizer, prompt, pil_image, target_width, target_height):
    if pil_image is not None:
        target_size = (int(target_width), int(target_height))
        pil_image, vae_pixel_values, cond_img_ids = model.visual_generator.process_image_aspectratio(pil_image, target_size)
        cond_img_ids[..., 0] = 1.0
        vae_pixel_values = vae_pixel_values.unsqueeze(0)
        width = pil_image.width
        height = pil_image.height
        resized_height, resized_width = visual_tokenizer.smart_resize(height, width, max_pixels=visual_tokenizer.image_processor.min_pixels)
        pil_image = pil_image.resize((resized_width, resized_height))
    else:
        vae_pixel_values = None
        cond_img_ids = None

    prompt, input_ids, pixel_values, grid_thws = model.preprocess_inputs(
        prompt, 
        [pil_image], 
        generation_preface=None,
        return_labels=False,
        propagate_exception=False,
        multimodal_type='single_image',
        fix_sample_overall_length_navit=False
        )
    attention_mask = torch.ne(input_ids, text_tokenizer.pad_token_id)
    input_ids = input_ids.unsqueeze(0)
    attention_mask = attention_mask.unsqueeze(0)
    if pixel_values is not None:
        pixel_values = torch.cat([
            pixel_values if pixel_values is not None else None
        ],dim=0)
    if grid_thws is not None:
        grid_thws = torch.cat([
            grid_thws if grid_thws is not None else None
        ],dim=0)
    return input_ids, pixel_values, attention_mask, grid_thws, vae_pixel_values

def main():
    parser = argparse.ArgumentParser(description='Analyze CLIP embeddings')
    parser.add_argument('--model_path', type=str, default="runwayml/stable-diffusion-inpainting")
    parser.add_argument('--device', type=str, default="cuda:0")
    parser.add_argument('--save_dir', type=str, default="codebook")
    parser.add_argument('--csv_path', type=str, required=True)
    parser.add_argument('--cache_dir', type=str, default=None,
                       help='Hugging Face cache directory for model/tokenizer downloads')
    parser.add_argument('--max_prompts', type=int, default=None,
                       help='If set, only process the first N prompts from the CSV (useful for memory/debug runs)')
    parser.add_argument('--encoder_idx', type=int, default=None, 
                       help='Encoder index for SD v3.5 (1: CLIP ViT-bigG, 2: CLIP ViT-L, 3: T5)')
    parser.add_argument('--save_all_encoders', action='store_true',
                       help='Save codebooks for all encoders in SD v3.5')
    args = parser.parse_args()

    device = torch.device(args.device)
    
    # Check model types
    is_sd_v3 = "stable-diffusion-3" in args.model_path
    
    # Create and process embeddings for specific encoder(s)
    if is_sd_v3:
        # Determine which encoders to process
        encoders_to_process = []
        if args.save_all_encoders:
            encoders_to_process = [1, 2, 3]
        elif args.encoder_idx is not None:
            encoders_to_process = [args.encoder_idx]
        else:
            # Default to first encoder if nothing specified
            encoders_to_process = [1]
        
        # Process each specified encoder
        for encoder_idx in encoders_to_process:
            print(f"Processing encoder {encoder_idx} for SD v3.5...")
            
            if encoder_idx == 1:
                # CLIP ViT-L
                print("Loading CLIP ViT-L tokenizer and text encoder...")
                tokenizer = CLIPTokenizer.from_pretrained(args.model_path, subfolder="tokenizer", cache_dir=args.cache_dir)
                text_encoder = CLIPTextModel.from_pretrained(
                    args.model_path, 
                    subfolder="text_encoder", 
                    cache_dir=args.cache_dir
                ).to(device)
                encoder_save_dir = f"{args.save_dir}_encoder1"
            elif encoder_idx == 2:
                # CLIP ViT-bigG
                print("Loading CLIP ViT-bigG tokenizer and text encoder...")
                tokenizer = CLIPTokenizer.from_pretrained(args.model_path, subfolder="tokenizer_2", cache_dir=args.cache_dir)
                text_encoder = CLIPTextModel.from_pretrained(
                    args.model_path, 
                    subfolder="text_encoder_2", 
                    cache_dir=args.cache_dir
                ).to(device)
                encoder_save_dir = f"{args.save_dir}_encoder2"
            elif encoder_idx == 3:
                # T5
                print("Loading T5 tokenizer and text encoder...")
                from transformers import T5Tokenizer, T5EncoderModel
                tokenizer = T5Tokenizer.from_pretrained(args.model_path, subfolder="tokenizer_3", cache_dir=args.cache_dir)
                text_encoder = T5EncoderModel.from_pretrained(
                    args.model_path,
                    subfolder="text_encoder_3",
                    torch_dtype=torch.float16,  # Use float16 instead of bfloat16
                    cache_dir=args.cache_dir
                ).to(device)
                encoder_save_dir = f"{args.save_dir}_encoder3"
            
            # Create codebook for this encoder
            codebook = CLIPEmbeddingCodebook(args.model_path, args.device)
            
            # Read prompts from CSV
            df = pd.read_csv(args.csv_path)
            prompts = df['prompt'].tolist()
            if args.max_prompts is not None:
                prompts = prompts[:args.max_prompts]
                print(f"Using first {len(prompts)} prompts (max_prompts={args.max_prompts})")
            
            # Process each prompt with the current encoder
            for prompt in tqdm(prompts, desc=f"Processing encoder {encoder_idx}"):
                tokens = tokenizer(
                    prompt,
                    padding="max_length",
                    max_length=tokenizer.model_max_length,
                    truncation=True,
                    return_tensors="pt"
                ).to(device)
                
                # Get embedding - depends on encoder type
                with torch.no_grad():
                    if encoder_idx == 3:  # T5
                        embedding = text_encoder(
                            input_ids=tokens.input_ids,
                            attention_mask=tokens.attention_mask
                        ).last_hidden_state[0]  # [seq_len, hidden_dim]

                        # Keep float16 dtype
                        embedding = embedding.to(torch.float16)
                    else:  # CLIP models
                        embedding = text_encoder(tokens.input_ids)[0][0]  # [seq_len, hidden_dim]
                
                # Add to codebook
                codebook.add_embedding(prompt, embedding)
            
            # Build index and save
            codebook.build_index()
            codebook.save(encoder_save_dir, None)
            print(f"Saved codebook for encoder {encoder_idx} to {encoder_save_dir}")
    else:
        # Original single encoder logic
        tokenizer = CLIPTokenizer.from_pretrained(args.model_path, subfolder="tokenizer", cache_dir=args.cache_dir)
        text_encoder = CLIPTextModel.from_pretrained(
            args.model_path, 
            subfolder="text_encoder", 
            cache_dir=args.cache_dir
        ).to(device)
        
        # Create CLIP embedding codebook
        codebook = CLIPEmbeddingCodebook(args.model_path, args.device)
        
        # Read prompts from CSV
        df = pd.read_csv(args.csv_path)
        prompts = df['prompt'].tolist()
        if args.max_prompts is not None:
            prompts = prompts[:args.max_prompts]
            print(f"Using first {len(prompts)} prompts (max_prompts={args.max_prompts})")
        
        # Process each prompt
        for prompt in tqdm(prompts):
            tokens = tokenizer(
                prompt,
                padding="max_length",
                max_length=tokenizer.model_max_length,
                truncation=True,
                return_tensors="pt"
            ).to(device)

            # Get CLIP embedding - store full sequence
            with torch.no_grad():
                embedding = text_encoder(tokens.input_ids)[0][0]  # [seq_len, hidden_dim]
            
            # Add to codebook
            codebook.add_embedding(prompt, embedding)
        
        # Build index and save
        codebook.build_index()
        codebook.save(args.save_dir, None)

if __name__ == "__main__":
    main() 