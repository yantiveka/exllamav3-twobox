#!/usr/bin/env python3
"""
Two-box batch generation check: four prompts of different lengths, generated in parallel.

Run on the test stand:

    python tests/test_two_box_batch.py --model-dir /models/Qwen3-1.7B/exl3/4.0bpw

Brings up a local front + back pair over 127.0.0.1 (split at K = N // 2), enqueues the four
prompts into the front's Generator and generates them in parallel with greedy sampling. The
front batches the active jobs into single forwards (bsz > 1); every hop carries the batch
metadata (slot ids, cache_seqlens, block_table), so both boxes update the same KV slots and
pages in lock-step, and jobs that finish early simply drop out of the batch. Per-slot
CMD_RESET keeps one job's dialogue start from wiping another's KV.

Prints each completion and the largest batch the back observed - it must exceed 1 for the
jobs to have actually overlapped.
"""

import argparse
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from exllamav3 import Cache, Config, Generator, GreedySampler, Model, Tokenizer
from exllamav3.constants import PAGE_SIZE
from exllamav3.net.link import Exl3Link
from serve_back import BackNode


PROMPTS = [
    "The capital of France is",
    "Name three primary colors and describe each in one sentence.",
    "Explain, step by step, what a single layer of a neural network computes.",
    (
        "Write a short paragraph explaining why the sky appears blue during the day and "
        "why sunsets turn red, and mention what happens to the light scattered away from "
        "the line of sight."
    ),
]


def main():
    parser = argparse.ArgumentParser(
        description = "Two-box batch generation: four prompts of different lengths in parallel"
    )
    parser.add_argument("--model-dir", type = str, required = True, help = "Path to the model directory")
    parser.add_argument("--max-new-tokens", type = int, default = 48, help = "Generation budget per job (default: 48)")
    parser.add_argument("--cache-size", type = int, default = 4096, help = "Cache size in tokens for both nodes (default: 4096)")
    parser.add_argument("--key-file", type = str, default = None, help = "Shared HMAC-SHA256 key file for the link (default: none)")
    parser.add_argument("--gpu-split", type = str, default = None, help = "Per-device VRAM budget in GB, comma separated (default: autosplit)")
    args = parser.parse_args()

    cache_size = ((args.cache_size + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE
    split = [float(s) for s in args.gpu_split.split(",")] if args.gpu_split else None

    # Back: layers [K, N) + final norm + head, served over loopback by a BackNode thread
    config_back = Config.from_directory(args.model_dir)
    k = config_back.num_hidden_layers // 2
    back_model = Model.from_config(config_back)
    back_model.setup_two_box("back", k)
    back_cache = Cache(back_model, max_num_tokens = cache_size)
    back_link = Exl3Link("back", host = "127.0.0.1", port = 0, key_file = args.key_file)
    back_link.listen()
    back_model.load(use_per_device = split, progressbar = True)
    back_node = BackNode(back_model, back_cache, back_link, default_cfg = {"temperature": 0.0})
    threading.Thread(target = back_node.run, daemon = True, name = "two-box-back").start()

    # Front: embedding + layers [0, K) + the Generator that drives the batch
    config_front = Config.from_directory(args.model_dir)
    front_model = Model.from_config(config_front)
    front_model.setup_two_box(
        "front", k,
        link = Exl3Link("front", host = "127.0.0.1", port = back_link.port, key_file = args.key_file),
    )
    front_cache = Cache(front_model, max_num_tokens = cache_size)
    front_model.load(use_per_device = split, progressbar = True)
    front_model.link.connect()

    tokenizer = Tokenizer.from_config(config_front)
    generator = Generator(front_model, front_cache, tokenizer)

    prompt_lens = [len(tokenizer.encode(p, encode_special_tokens = True)[0]) for p in PROMPTS]
    print(f"\n -- four prompts ({prompt_lens} tokens), split at K = {k}, up to {args.max_new_tokens} tokens each")

    t0 = time.time()
    results = generator.generate(
        PROMPTS,
        max_new_tokens = args.max_new_tokens,
        sampler = GreedySampler(),
        completion_only = True,
    )
    dt = time.time() - t0

    for p, plen, r in zip(PROMPTS, prompt_lens, results):
        print(f"\n prompt ({plen} tokens): {p}")
        print(f" completion: {r}")

    print(f"\n -- done in {dt:.1f} s; max batch the back saw: {back_node.max_hop_bsz}")
    assert back_node.max_hop_bsz > 1, \
        "the jobs never overlapped into a batch - raise --max-new-tokens or check the prompts"


if __name__ == "__main__":
    main()