#!/usr/bin/env python3
# Build a prompt pool (user turns only) from a public instruction dataset, in the
# {"conversations":[{"role":"user","content":...}]} format generate_data.py expects.
# Runs inside the ROCm image (has `datasets`). Usage:
#   python3 scripts/prepare_prompts.py --n 150000 --out data/prompts.jsonl
import argparse
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="allenai/tulu-3-sft-mixture")
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=150000)
    ap.add_argument("--out", default="data/prompts.jsonl")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    from datasets import load_dataset

    ds = load_dataset(args.dataset, split=args.split, streaming=True)
    n = 0
    with open(args.out, "w") as f:
        for ex in ds:
            convs = ex.get("messages") or ex.get("conversations")
            user = None
            if convs:
                for m in convs:
                    role = m.get("role") or m.get("from")
                    if role in ("user", "human"):
                        user = m.get("content") or m.get("value")
                        break
            elif ex.get("prompt"):
                user = ex["prompt"]
            if not user:
                continue
            f.write(json.dumps({"conversations": [{"role": "user", "content": user}]}, ensure_ascii=False) + "\n")
            n += 1
            if n >= args.n:
                break
    print(f"wrote {n} prompts -> {args.out}")


if __name__ == "__main__":
    main()
