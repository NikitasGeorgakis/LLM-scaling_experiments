#!/usr/bin/env python3
"""Tests of the latency term of C_eff (otdepth._efficiency_cost) on tiny random
models (CPU, no downloads, seconds):   python3 test_ceff.py

  L1  the latency is that of the block against the model without it: a block
      that takes a known extra time raises C_eff by a quarter of the ratio
  L2  the call leaves the model as it found it: same blocks, gate at 0, base
      logits bit-exact, and the base model back after `inserted`
  L3  eval_candidate stores the same C_eff at every gamma > 0 and 0 at gamma = 0
"""
import copy
import os
import sys
import time

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import otdepth as od                      # noqa: E402


def tiny(arch, n_layers=4):
    torch.manual_seed(0)
    if arch == "gpt2":
        from transformers import GPT2Config, GPT2LMHeadModel
        m = GPT2LMHeadModel(GPT2Config(vocab_size=101, n_positions=128, n_embd=32,
                                       n_layer=n_layers, n_head=4))
    elif arch == "neox":
        from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
        m = GPTNeoXForCausalLM(GPTNeoXConfig(
            vocab_size=101, hidden_size=32, num_hidden_layers=n_layers,
            num_attention_heads=4, intermediate_size=128, max_position_embeddings=128))
    else:
        from transformers import LlamaConfig, LlamaForCausalLM
        m = LlamaForCausalLM(LlamaConfig(
            vocab_size=101, hidden_size=32, intermediate_size=64,
            num_hidden_layers=n_layers, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=128))
    m.eval()
    m.config.use_cache = False
    return m


class Slow(nn.Module):
    """A block that takes `seconds` longer than the one it wraps."""

    def __init__(self, block, seconds):
        super().__init__()
        self.block, self.seconds = block, seconds

    def forward(self, *args, **kwargs):
        time.sleep(self.seconds)
        return self.block(*args, **kwargs)


def main():
    pool = torch.randint(0, 100, (5, 2, 64), generator=torch.Generator().manual_seed(1))
    for arch in ("gpt2", "neox", "llama"):
        model = tiny(arch)
        n0 = len(od.get_blocks(model))
        with torch.no_grad():
            base = model(input_ids=pool[0], use_cache=False).logits.clone()
            t0 = time.perf_counter()
            for b in pool:
                model(input_ids=b, use_cache=False)
            t_pass = (time.perf_counter() - t0) / len(pool)
        extra = max(t_pass, 0.01)                      # the block at least doubles the time
        cand = Slow(copy.deepcopy(od.get_blocks(model)[1]), extra)
        n_cand = sum(p.numel() for p in cand.parameters())
        n_all = n_cand + sum(p.numel() for p in model.parameters())

        # L1 and L2, first half
        with od.inserted(model, 1, cand, 0.0) as gate:
            before = list(od.get_blocks(model))
            c = od._efficiency_cost(model, cand, gate, pool, "cpu")
            lat = (c - 0.75 * n_cand / n_all) / 0.25
            assert lat > 0.4, (arch, lat)               # 0 if the block ran in both timings
            after = list(od.get_blocks(model))
            assert len(after) == n0 + 1 and all(x is y for x, y in zip(before, after))
            assert model.config.num_hidden_layers == n0 + 1 and gate.gamma == 0.0
            with torch.no_grad():
                assert torch.equal(model(input_ids=pool[0], use_cache=False).logits, base)
        # L2, second half
        assert len(od.get_blocks(model)) == n0 and model.config.num_hidden_layers == n0
        with torch.no_grad():
            assert torch.equal(model(input_ids=pool[0], use_cache=False).logits, base)

        # L3
        losses, probes = od.base_pass(model, pool, "cpu")
        recs, _ = od.eval_candidate(model, pool, losses, probes, 1, cand,
                                    [0.0, 0.1, 1.0], "cpu")
        v = {r["Ceff"] for g, r in recs.items() if float(g) > 0}
        assert recs["0.0"]["Ceff"] == 0.0 and len(v) == 1 and min(v) > 0.75 * n_cand / n_all + 0.1
        print(f"{arch}: latency term of a block that adds {extra * 1e3:.0f} ms to a "
              f"{t_pass * 1e3:.0f} ms pass: {lat:.2f}; model restored, one C_eff per candidate")
    print("ALL C_EFF TESTS PASSED")


if __name__ == "__main__":
    main()
