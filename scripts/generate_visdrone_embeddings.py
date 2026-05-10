"""
Generate VisDrone category CLIP text embeddings.

Usage:
    python scripts/generate_visdrone_embeddings.py
    python scripts/generate_visdrone_embeddings.py --output ./datasets/category_embeddings_visdrone.npy

Requires either:
  - HuggingFace CLIP model at ./ckpt/clip/clip-vit-large-patch14/ (matches runtime config)
  - Or: pip install git+https://github.com/openai/CLIP.git (auto-download)
"""

import os
import sys
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

VISDRONE_DESCRIPTIONS = [
    "a pedestrian walking",
    "a group of people",
    "a bicycle on the road",
    "a car on the road",
    "a van parked",
    "a truck driving",
    "a tricycle moving",
    "an awning tricycle",
    "a bus on the street",
    "a motorcycle riding",
]


def get_embeddings_hf(texts, model_path, device="cuda"):
    from transformers import CLIPTokenizer, CLIPTextModel
    import torch

    tokenizer = CLIPTokenizer.from_pretrained(model_path)
    transformer = CLIPTextModel.from_pretrained(model_path).to(device)
    transformer.eval()

    with torch.no_grad():
        batch = tokenizer(
            texts, truncation=True, max_length=77,
            padding="max_length", return_tensors="pt",
        )
        tokens = batch["input_ids"].to(device)
        outputs = transformer(input_ids=tokens)

        eos_indices = batch["attention_mask"].sum(dim=1) - 1
        batch_indices = torch.arange(len(texts), device=device)
        pooled = outputs.last_hidden_state[batch_indices, eos_indices]
        pooled = pooled / torch.linalg.norm(pooled, dim=-1, keepdim=True)

    return pooled.cpu().numpy().astype(np.float32)


def get_embeddings_openai(texts, model_name="ViT-L/14", device="cuda"):
    import clip
    import torch

    model, _ = clip.load(model_name, jit=False, device=device)
    model.eval()

    with torch.no_grad():
        tokens = clip.tokenize(texts).to(device)
        embeddings = model.encode_text(tokens)
        embeddings = embeddings / torch.linalg.norm(embeddings, dim=-1, keepdim=True)

    return embeddings.cpu().numpy().astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", type=str, default="hf",
                        choices=["hf", "openai"],
                        help="hf=HuggingFace, openai=OpenAI CLIP")
    parser.add_argument("--model_path", type=str,
                        default="./ckpt/clip/clip-vit-large-patch14/")
    parser.add_argument("--output", type=str,
                        default="./datasets/category_embeddings_visdrone.npy")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    if args.method == "hf":
        if not os.path.exists(args.model_path):
            print(f"[WARN] HF model not found at {args.model_path}")
            print("[INFO] Falling back to OpenAI CLIP...")
            embeddings = get_embeddings_openai(VISDRONE_DESCRIPTIONS, device=args.device)
        else:
            embeddings = get_embeddings_hf(
                VISDRONE_DESCRIPTIONS, args.model_path, device=args.device)
    else:
        embeddings = get_embeddings_openai(VISDRONE_DESCRIPTIONS, device=args.device)

    print(f"Generated embeddings shape: {embeddings.shape}  (expect (10, 768))")
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    np.save(args.output, embeddings)
    print(f"Saved to: {args.output}")


if __name__ == "__main__":
    main()
