"""Upload trained model + app to Hugging Face Hub."""
import argparse
import os
import shutil

from huggingface_hub import HfApi, create_repo


REPO_CARD = """---
language: en
license: mit
tags:
  - text-generation
  - gpt
  - from-scratch
  - pytorch
---

# My GPT — 30M Parameter Text Generation from Scratch

A GPT-style transformer with 30M parameters trained on Shakespeare + Alpaca + OpenWebText, built entirely from scratch in PyTorch. Runs on Apple M1 via MPS.

## Model Details
- Architecture: GPT (decoder-only transformer, 6 layers, 6 heads, 384 embed dim)
- Tokenizer: BPE — GPT-2 encoding (50,257 vocab)
- Training data: Shakespeare + Alpaca 52K + OpenWebText sample (~46M chars)
- Parameters: ~30M
- Best val loss: 3.4163
- Device trained on: Apple M1 (MPS)

## Usage

```python
import torch
from model import GPT, GPTConfig
from tokenizer import load_tokenizer
from generate import load_model, generate_text

device = torch.device("cpu")
tokenizer = load_tokenizer("tokenizer.json")
model = load_model("checkpoints/best_model.pt", device)

output = generate_text(model, tokenizer, "To be or not to be", max_new_tokens=200, device=device)
print(output)
```

## Chat Interface

```bash
python app.py
# open http://127.0.0.1:5000
```
"""


def upload(args):
    api = HfApi(token=args.token)

    repo_id = f"{args.username}/{args.repo_name}"
    print(f"Creating / updating repo: {repo_id}")

    create_repo(repo_id, token=args.token, exist_ok=True, repo_type="model")

    files_to_upload = [
        "model.py",
        "tokenizer.py",
        "data_loader.py",
        "generate.py",
        "app.py",
        "train.py",
        "tokenizer.json",
        "checkpoints/best_model.pt",
        "requirements.txt",
    ]

    files_to_upload.append("README.md")

    for fpath in files_to_upload:
        if not os.path.exists(fpath):
            print(f"  SKIP (not found): {fpath}")
            continue
        print(f"  Uploading {fpath} ...")
        api.upload_file(
            path_or_fileobj=fpath,
            path_in_repo=fpath,
            repo_id=repo_id,
            repo_type="model",
            token=args.token,
        )

    print(f"\nDone! Model at: https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--username", required=True, help="Your Hugging Face username")
    parser.add_argument("--repo_name", default="my-gpt-from-scratch")
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"), help="HF write token")
    args = parser.parse_args()

    if not args.token:
        raise ValueError("Set HF_TOKEN env var or pass --token")

    upload(args)
