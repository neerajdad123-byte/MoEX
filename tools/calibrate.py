#!/usr/bin/env python3
# MoEx calibration harness (#1/#6).
#
# Phase A oracle protocol (your 500-prompt plan):
#   1. load model, send "hi"  -> trace which experts fire -> pin seed domain
#   2. replay 500 prompts, trace every (layer, token, expert) activation
#   3. offline: activation-freq matrix, per-domain Markov, domain
#      profiles, co-occurrence embeddings
#   4. feed to PredictorStack (Phase B) to train Markov + branch counter
#
# This Phase A stub emits a trace schema MoEx can consume. The real
# tracer hooks the router 'ids' tensor (the ground truth) per layer.
#
# Usage:  python tools/calibrate.py --model Qwen_...-Q4_K_M.gguf \
#                       --seed "hi" --prompts prompts.txt --out trace.jsonl
import argparse, json, sys


def trace_prompt(text: str) -> dict:
    """Stub: real v1 runs the model and returns per-layer top-k ids.

    Returns {"prompt": text, "layers": [{ "ids": [...] }, ...]}.
    The hook point is the router's 'ids' tensor after top-k in
    llama.cpp's build_moe_ffn (line ~1915 of llama-graph.cpp).
    """
    # TODO(Phase A): wire to the engine's decode loop to capture
    # real ids. For now emit a schema-only record.
    return {"prompt": text, "layers": []}


def main() -> None:
    ap = argparse.ArgumentParser(description="MoEx 500-prompt calibration trace")
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", default="hi")
    ap.add_argument("--prompts", help="file with one prompt per line")
    ap.add_argument("--out", default="trace.jsonl")
    args = ap.parse_args()

    records = [trace_prompt(args.seed)]
    if args.prompts:
        with open(args.prompts) as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(trace_prompt(line))

    with open(args.out, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"MoEx calibrate: traced {len(records)} prompts -> {args.out}")


if __name__ == "__main__":
    main()
