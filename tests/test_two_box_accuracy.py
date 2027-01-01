#!/usr/bin/env python3
"""
Two-box accuracy check: KL divergence and top-1 agreement of the split model against the
full model.

Runs on the test stand with a small Qwen model:

    python tests/test_two_box_accuracy.py --model-dir /models/Qwen3-1.7B/exl3/4.0bpw

Phase A loads the full model in one process and runs the prompt plus N greedy decode steps
(10 by default), keeping every step's logits as the reference. Phase B then brings up a
local front + back pair over 127.0.0.1 with the split at K = N // 2 (front: embedding and
layers [0, K); back: layers [K, N), final norm and head), runs the same prompt in the
logits-return mode (CMD_LOGITS - no sample_cfg, so the back answers with the full logits)
and prints, per step:

  - the KL divergence KL(reference || two-box) via F.kl_div
  - whether the greedy top-1 token matches

and a summary: the mean KL and the top-1 match percentage. The two-box run differs from the
reference only by the bfloat16 hidden state crossing the link, so the KL measures exactly
the cost of the split.
"""

import argparse
import os
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F

from exllamav3 import Cache, Config, Model, Tokenizer
from exllamav3.constants import PAGE_SIZE
from exllamav3.net.link import Exl3Link
from serve_back import BackNode


DEFAULT_PROMPT = (
    "Explain why the sky appears blue during the day and why sunsets appear red. "
    "Give a short, clear explanation."
)


def _encode(tokenizer: Tokenizer, prompt: str) -> torch.Tensor:
    ids = tokenizer.encode(prompt, encode_special_tokens = True)
    assert ids.dim() == 2 and ids.shape[1] >= 2, "prompt must encode to at least 2 tokens"
    return ids


def _split(gpu_split: str | None) -> list[float] | None:
    return [float(s) for s in gpu_split.split(",")] if gpu_split else None


def run_reference(model_dir: str, prompt_ids: torch.Tensor, n_steps: int,
                  cache_size: int, gpu_split: str | None) -> list[torch.Tensor]:
    """
    Phase A: the full model in one process, greedy decode. Returns one [vocab] fp32 CPU
    tensor per step: the logits that predict the step's token.
    """

    config = Config.from_directory(model_dir)
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens = cache_size)
    model.load(use_per_device = _split(gpu_split), progressbar = True)

    # Recurrent models (GDN / linear attention) carry state across steps: one state per run,
    # advanced by every prefill and forward. Plain models run without it. State creation clears
    # the cache's recurrent tensors in place, so it runs under inference mode, exactly like the
    # Generator does
    rs = None
    if model.recurrent_state_cls is not None:
        with torch.inference_mode():
            rs = [cache.get_new_state()]

    logits = []
    params = {"attn_mode": "flash_attn", "cache": cache, "past_len": 0,
              "batch_shape": (1, cache_size)}
    if rs is not None:
        params["recurrent_states"] = rs
    model.prefill(input_ids = prompt_ids[:, :-1], params = params)
    cur = prompt_ids[:, -1:]
    past = prompt_ids.shape[1] - 1
    for _ in range(n_steps):
        params = {"attn_mode": "flash_attn", "cache": cache, "past_len": past,
                  "batch_shape": (1, cache_size)}
        if rs is not None:
            params["recurrent_states"] = rs
        out = model.forward(input_ids = cur, params = params)
        lg = out[0, -1].float().cpu()
        logits.append(lg)
        cur = lg.argmax().view(1, 1)
        past += 1

    model.unload()
    return logits


def run_two_box(model_dir: str, prompt_ids: torch.Tensor, n_steps: int,
                cache_size: int, gpu_split: str | None,
                key_file: str | None) -> list[torch.Tensor]:
    """
    Phase B: a local front + back pair over 127.0.0.1, split at K = N // 2. The front drives
    the same greedy loop; every step's hop is a last step without a sample_cfg, so the back
    answers with CMD_LOGITS. Returns one [vocab] fp32 CPU tensor per step.
    """

    config_back = Config.from_directory(model_dir)
    config_front = Config.from_directory(model_dir)
    k = config_back.num_hidden_layers // 2

    # Back: layers [K, N) + final norm + head, served by a BackNode in a worker thread
    back_model = Model.from_config(config_back)
    back_model.setup_two_box("back", k)
    back_cache = Cache(back_model, max_num_tokens = cache_size)
    back_link = Exl3Link("back", host = "127.0.0.1", port = 0, key_file = key_file)
    back_link.listen()
    back_model.load(use_per_device = _split(gpu_split), progressbar = True)
    back_node = BackNode(back_model, back_cache, back_link, default_cfg = {"temperature": 0.0})
    threading.Thread(target = back_node.run, daemon = True, name = "two-box-back").start()

    # Front: embedding + layers [0, K), connecting to the back over loopback
    front_model = Model.from_config(config_front)
    front_model.setup_two_box(
        "front", k,
        link = Exl3Link("front", host = "127.0.0.1", port = back_link.port, key_file = key_file),
    )
    front_cache = Cache(front_model, max_num_tokens = cache_size)
    front_model.load(use_per_device = _split(gpu_split), progressbar = True)
    front_model.link.connect()

    # The front carries the recurrent state across steps, exactly as phase A does; the back
    # node maintains its own per-slot states from the hop metadata
    rs = None
    if front_model.recurrent_state_cls is not None:
        with torch.inference_mode():
            rs = [front_cache.get_new_state()]

    logits = []
    params = {"attn_mode": "flash_attn", "cache": front_cache, "past_len": 0,
              "batch_shape": (1, cache_size)}
    if rs is not None:
        params["recurrent_states"] = rs
    front_model.prefill(input_ids = prompt_ids[:, :-1], params = params)
    cur = prompt_ids[:, -1:]
    past = prompt_ids.shape[1] - 1
    for _ in range(n_steps):
        params = {"attn_mode": "flash_attn", "cache": front_cache, "past_len": past,
                  "batch_shape": (1, cache_size)}
        if rs is not None:
            params["recurrent_states"] = rs
        out = front_model.forward(input_ids = cur, params = params)
        lg = out[0, -1].float().cpu()
        logits.append(lg)
        cur = lg.argmax().view(1, 1)
        past += 1

    return logits


def main():
    parser = argparse.ArgumentParser(
        description = "Two-box accuracy check: KL divergence and top-1 agreement vs the full model"
    )
    parser.add_argument("--model-dir", type = str, required = True, help = "Path to the model directory")
    parser.add_argument("--prompt", type = str, default = DEFAULT_PROMPT, help = "Test prompt")
    parser.add_argument("--max-new-tokens", type = int, default = 10, help = "Greedy decode steps to compare (default: 10)")
    parser.add_argument("--cache-size", type = int, default = 4096, help = "Cache size in tokens for both phases (default: 4096)")
    parser.add_argument("--key-file", type = str, default = None, help = "Shared HMAC-SHA256 key file for the link (default: none)")
    parser.add_argument("--gpu-split", type = str, default = None, help = "Per-device VRAM budget in GB, comma separated (default: autosplit)")
    args = parser.parse_args()

    cache_size = ((args.cache_size + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE

    config = Config.from_directory(args.model_dir)
    tokenizer = Tokenizer.from_config(config)
    prompt_ids = _encode(tokenizer, args.prompt)
    n_prompt = prompt_ids.shape[1]
    need = n_prompt + args.max_new_tokens + 1
    assert cache_size >= need, f"cache size {cache_size} < prompt + steps ({need}); raise --cache-size"

    print(f" -- model: {args.model_dir}")
    print(f" -- prompt: {n_prompt} tokens, {args.max_new_tokens} greedy steps, split at K = {config.num_hidden_layers // 2}")

    print("\n -- Phase A: full model, single process (reference)...")
    ref = run_reference(args.model_dir, prompt_ids, args.max_new_tokens, cache_size, args.gpu_split)

    print("\n -- Phase B: two-box front + back over 127.0.0.1...")
    tb = run_two_box(args.model_dir, prompt_ids, args.max_new_tokens, cache_size, args.gpu_split, args.key_file)

    n = min(len(ref), len(tb))
    print(f"\n {'step':>4}  {'KL(ref||tb)':>12}  {'top-1':>6}  {'ref':>7}  {'tb':>7}")
    kls = []
    matches = 0
    for i in range(n):
        r, t = ref[i].unsqueeze(0), tb[i].unsqueeze(0)
        kl = F.kl_div(F.log_softmax(t, dim = -1), F.softmax(r, dim = -1), reduction = "batchmean").item()
        rt, tt = int(r.argmax()), int(t.argmax())
        match = rt == tt
        matches += match
        kls.append(kl)
        print(f" {i:>4}  {kl:>12.6f}  {'ok' if match else 'MISS':>6}  {rt:>7}  {tt:>7}")

    mean_kl = sum(kls) / len(kls)
    print(f"\n mean KL divergence: {mean_kl:.6f}")
    print(f" top-1 match: {matches}/{n} ({100.0 * matches / n:.1f}%)")


if __name__ == "__main__":
    main()