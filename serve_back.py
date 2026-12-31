#!/usr/bin/env python3
"""
Two-box back node: the second PC of a split deployment.

Loads the layers [K, N) plus the final norm and the output head of a model, distributes them
over the local GPUs with the regular autosplit load, and serves them to the front box over
the Exl3Link TCP transport (see tests/docs/TWO-BOX-ARCHITECTURE.md):

  CMD_RESET   open a new dialogue - clear the KV cache
  CMD_HOP     hidden state [bsz, seq, hidden] (bfloat16) from the front:
                flags=0       intermediate prefill chunk - fill the KV cache, no answer
                FLAG_LAST     final chunk / decode step - run the head and answer with
                              CMD_TOKEN (4 bytes per row: the back samples with the hop's
                              temperature/top_p/top_k/seed sample_cfg) or CMD_LOGITS (the
                              full bf16 logits, debug / KL-test mode, no sample_cfg)

The front is the single scheduler: past_len arrives with every hop and the back trusts it
(invariant 1). The receive tensor lands on the device of layer K, not cuda:0 (invariant 2).
On a lost connection the back resets its KV cache and waits for the front to reconnect
(invariant 3).

Usage (on the second PC):

    python serve_back.py --model-dir /models/qwen3-30b-moe/exl3/4.0bpw \
        --split-layer 24 --host 0.0.0.0 --port 25000 --key-file /keys/exl3.key \
        --max-seq-len 16384
"""

import argparse
import os
import struct
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import torch

from exllamav3 import Cache, Config, Model
from exllamav3.constants import PAGE_SIZE
from exllamav3.net.link import Cmd, Exl3Link, FLAG_LAST


class BackNode:
    """
    Serves one CMD_HOP/CMD_RESET stream from the front at a time.
    """

    def __init__(self, model: Model, cache: Cache, link: Exl3Link, default_cfg: dict):
        self.model = model
        self.cache = cache
        self.link = link
        self.default_cfg = default_cfg
        # Invariant 2: the hidden state arrives on the device of layer K, the first module
        # this node loaded - not hard on cuda:0
        self.recv_device = model.two_box_recv_device
        assert self.recv_device is not None, "back node: model.load() must run before serving"
        self.kv_position = 0
        self._block_tables = {}
        # Sampling RNG bookkeeping: a seed in the hop's sample_cfg (or the node default) is
        # applied at every dialogue boundary, so a fixed seed reproduces a dialogue while the
        # RNG keeps advancing between the steps of one dialogue
        self._applied_seed = None
        self._reseed_pending = True


    def reset_kv(self):
        """
        CMD_RESET / invariant 3: drop the dialogue state. The front restarts at past_len 0, so
        stale KV beyond the new positions is never read again; zeroing keeps the cache clean
        for the next dialogue.
        """
        self.kv_position = 0
        self._block_tables.clear()
        self._reseed_pending = True
        for t in self.cache.get_all_tensors():
            t.zero_()


    def _block_table(self, bsz: int) -> torch.Tensor:
        """
        Per-row page ranges inside this node's paged cache: row r owns physical pages
        [r * per_row, (r + 1) * per_row). The kernels bound their reads by cache_seqlens, so
        the full-width table is built once per batch size and reused for every hop.
        """
        bt = self._block_tables.get(bsz)
        if bt is None:
            total_pages = self.cache.max_num_tokens // PAGE_SIZE
            per_row = max(1, total_pages // bsz)
            bt = torch.stack([
                torch.arange(r * per_row, (r + 1) * per_row, dtype = torch.int32)
                for r in range(bsz)
            ])
            self._block_tables[bsz] = bt
        return bt


    def params_for(self, bsz: int, seq_len: int, past_len: int) -> dict:
        total_pages = self.cache.max_num_tokens // PAGE_SIZE
        per_row = max(1, total_pages // bsz)
        pages = (past_len + seq_len + PAGE_SIZE - 1) // PAGE_SIZE
        if pages > per_row:
            raise ValueError(
                f"back cache: a hop needs {pages} pages per row but bsz={bsz} leaves {per_row} "
                f"(max_seq_len={self.cache.max_num_tokens}); raise --max-seq-len or lower the batch"
            )
        cache_seqlens = torch.full((bsz,), past_len, dtype = torch.int32)
        return {
            "attn_mode": "flash_attn",
            "cache": self.cache,
            "block_table": self._block_table(bsz),
            "cache_seqlens": cache_seqlens,
            # RoPE: positions[r] is the row's start position; the kernels derive
            # position_ids = arange(seq_len) + positions, so layers [K, N) rotate with the
            # same absolute positions the front used
            "positions": cache_seqlens,
        }


    def sample(self, logits: torch.Tensor, cfg: dict | None) -> torch.Tensor:
        """
        Sample one next token per row from logits [bsz, 1, vocab] - the production path that
        answers a CMD_HOP with 4 bytes per row (CMD_TOKEN) instead of the full logits.

        temperature <= 0 (the node default) is greedy; top_k keeps the k largest logits;
        top_p < 1 truncates to the nucleus. The hop's sample_cfg overrides the node defaults
        key by key; recognized keys: temperature (alias "temp"), top_p, top_k, seed. A seed is
        applied at dialogue boundaries (CMD_RESET, link loss), so a fixed seed reproduces a
        dialogue while consecutive steps stay independent draws.
        """
        bsz = logits.shape[0]
        cfg = {**(self.default_cfg or {}), **(cfg or {})}
        temp = float(cfg.get("temperature", cfg.get("temp", 0.0)))
        top_p = float(cfg.get("top_p", 1.0))
        top_k = int(cfg.get("top_k", 0))
        seed = cfg.get("seed")
        if seed is not None:
            seed = int(seed)
            if self._reseed_pending or seed != self._applied_seed:
                torch.manual_seed(seed)
                self._applied_seed = seed
            self._reseed_pending = False
        out = torch.empty(bsz, 1, dtype = torch.int32)
        for r in range(bsz):
            row = logits[r, 0].float()
            if temp <= 0.0:
                out[r, 0] = int(row.argmax())
                continue
            row = row / temp
            if top_k > 0:
                k = min(top_k, row.numel())
                threshold = torch.topk(row, k).values[-1]
                row = row.masked_fill(row < threshold, float("-inf"))
            if top_p < 1.0:
                v, _ = torch.sort(row, descending = True)
                p = torch.softmax(v, dim = -1)
                cum = torch.cumsum(p, dim = 0)
                v = v.masked_fill((cum - p) >= top_p, float("-inf"))
                row = v
            probs = torch.softmax(row, dim = -1)
            out[r, 0] = int(torch.multinomial(probs, 1)[0])
        return out


    def handle_hop(self, pkt):
        x = pkt.tensor
        bsz, seq_len = int(x.shape[0]), int(x.shape[1])
        past_len = int(pkt.past_len)
        params = self.params_for(bsz, seq_len, past_len)
        if pkt.flags & FLAG_LAST:
            # Final prefill chunk or decode step: run the head on the last position. With a
            # sample_cfg the back samples and answers with CMD_TOKEN (production, 4 bytes per
            # row); without one it answers with the raw logits (CMD_LOGITS, debug / KL test)
            params["last_tokens_only"] = 1
            logits = self.model.forward(x, params)          # [bsz, 1, vocab]
            if pkt.sample_cfg is not None:
                self.link.send_token(self.sample(logits, pkt.sample_cfg))
            else:
                self.link.send_tensor(logits, cmd = Cmd.LOGITS)
        else:
            # Intermediate prefill chunk: fill the KV cache, no answer
            self.model.prefill(x, params)
        self.kv_position = past_len + seq_len


    def serve_stream(self):
        while True:
            pkt = self.link.recv_packet(device = self.recv_device)
            if pkt.cmd == Cmd.RESET:
                slot = struct.unpack("<i", pkt.payload[:4])[0] if len(pkt.payload) >= 4 else 0
                self.reset_kv()
                print(f" -- two-box back: RESET slot {slot}, KV cache cleared")
            elif pkt.cmd == Cmd.HOP:
                self.handle_hop(pkt)
            # Anything else (PONG, stray CONTROL) is ignored


    def run(self):
        while True:
            print(" -- two-box back: waiting for the front...")
            try:
                self.link.accept_next()
                print(f" -- two-box back: front connected from {self.link.peer}")
                self.serve_stream()
            except (ConnectionError, OSError) as e:
                # A lost stream or a handshake against a stale connection from the front's
                # reconnect loop: both land here
                print(f" -- two-box back: link lost ({e!r})")
            # Invariant 3: reset the KV cache and go back to accept()
            self.reset_kv()


def main():
    parser = argparse.ArgumentParser(
        description = "Two-box back node: layers [split_layer, N) + head, served to the front box over TCP"
    )
    parser.add_argument("--model-dir", type = str, required = True, help = "Path to the model directory")
    parser.add_argument("--split-layer", type = int, required = True, help = "Layer index K: this node serves layers [K, N)")
    parser.add_argument("--host", type = str, default = "0.0.0.0", help = "Bind address (default: 0.0.0.0)")
    parser.add_argument("--port", type = int, default = 25000, help = "Listen port (default: 25000)")
    parser.add_argument("--key-file", type = str, default = None, help = "Shared HMAC-SHA256 key file (at least 32 bytes)")
    parser.add_argument("--max-seq-len", type = int, default = 8192, help = "KV cache capacity in tokens (default: 8192)")
    parser.add_argument("--gpu-split", type = str, default = None, help = "Per-device VRAM budget in GB, comma separated (default: autosplit)")
    parser.add_argument("--temperature", type = float, default = 0.0, help = "Default sampling temperature; 0 = greedy (default: 0.0)")
    parser.add_argument("--top-p", type = float, default = 1.0, help = "Default nucleus top-p (default: 1.0)")
    parser.add_argument("--top-k", type = int, default = 0, help = "Default top-k truncation, 0 = off (default: 0)")
    parser.add_argument("--seed", type = int, default = None, help = "Default sampling seed, applied at dialogue boundaries (default: none)")
    parser.add_argument("--load-verbose", action = "store_true", help = "Verbose loading output")
    args = parser.parse_args()

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    model.setup_two_box("back", args.split_layer)

    max_num_tokens = ((args.max_seq_len + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE
    cache = Cache(model, max_num_tokens = max_num_tokens)

    link = Exl3Link("back", host = args.host, port = args.port, key_file = args.key_file)
    link.listen()

    split = [float(s) for s in args.gpu_split.split(",")] if args.gpu_split else None
    print(
        f" -- two-box back: layers [{args.split_layer}, {model.two_box_num_layers}) + head, "
        f"cache {max_num_tokens} tokens, listening on {args.host}:{link.port}"
    )
    model.load(use_per_device = split, progressbar = True, verbose = args.load_verbose)

    node = BackNode(
        model, cache, link,
        default_cfg = {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "seed": args.seed,
        },
    )
    try:
        node.run()
    except KeyboardInterrupt:
        print("\n -- two-box back: shutting down")
        link.close(server = True)


if __name__ == "__main__":
    main()