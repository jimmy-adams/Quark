#!/usr/bin/env python3
# Measure EAGLE-3 speedup: baseline serve vs spec serve on the target model.
# Reads acceptance length (AL) from the spec serve's Prometheus /metrics.
# Usage: python3 scripts/bench.py --eval data/onpolicy_eval.jsonl --model target \
#            --baseline-port 8000 --spec-port 8100 [--n 40] [--max-tokens 512]
import argparse
import json
import re
import time
import urllib.request


def post(url, payload, timeout=600):
    r = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def scrape_al(root):
    with urllib.request.urlopen(root + "/metrics", timeout=30) as resp:
        txt = resp.read().decode()
    m = {}
    for g in re.finditer(r"^(vllm:spec_decode_[a-z_]+)\{[^}]*\}\s+([0-9eE.+-]+)", txt, re.M):
        m[g.group(1)] = m.get(g.group(1), 0.0) + float(g.group(2))
    drafts = m.get("vllm:spec_decode_num_drafts_total", 0)
    acc = m.get("vllm:spec_decode_num_accepted_tokens_total", 0)
    return (1.0 + acc / drafts) if drafts else None


def load_prompts(path, n):
    out = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            convs = json.loads(line).get("conversations", [])
            u = [
                {"role": "user", "content": m.get("content") or m.get("value")}
                for m in convs
                if (m.get("role") or m.get("from")) == "user"
            ]
            if u:
                out.append([u[0]])
            if len(out) >= n:
                break
    return out


def run(port, model, prompts, max_tokens):
    ep = f"http://localhost:{port}/v1"
    post(ep + "/chat/completions", {"model": model, "messages": prompts[0], "max_tokens": 64, "temperature": 0})
    t0 = time.time()
    tot = 0
    for msgs in prompts:
        r = post(
            ep + "/chat/completions", {"model": model, "messages": msgs, "max_tokens": max_tokens, "temperature": 0}
        )
        tot += r.get("usage", {}).get("completion_tokens", 0)
    dt = time.time() - t0
    return tot / dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True)
    ap.add_argument("--model", default="target", help="served-model-name on both serves")
    ap.add_argument("--baseline-port", type=int, default=8000)
    ap.add_argument("--spec-port", type=int, default=8100)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--max-tokens", type=int, default=512)
    args = ap.parse_args()

    prompts = load_prompts(args.eval, args.n)
    print(f"Benchmarking {len(prompts)} prompts, concurrency=1, max_tokens={args.max_tokens}, temp=0")
    base = run(args.baseline_port, args.model, prompts, args.max_tokens)
    spec = run(args.spec_port, args.model, prompts, args.max_tokens)
    al = scrape_al(f"http://localhost:{args.spec_port}")
    print(f"baseline: {base:.1f} tok/s")
    print(f"eagle3  : {spec:.1f} tok/s" + (f"  (AL={al:.2f})" if al else ""))
    print(f"SPEEDUP : {spec / base:.2f}x")


if __name__ == "__main__":
    main()
