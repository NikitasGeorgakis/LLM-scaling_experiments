"""Apply Cao et al. (2026), Algorithm 1, to a local Llama causal LM.

Run without network access. A small random model can be tested with --smoke.
The checkpoint itself is never modified. No training or corpus evaluation.
"""
import argparse
import copy
import json
import tempfile
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from otdus_paper import fuse_pair, insertion_positions, MAX_ITER, REG, TOL


def numpy_state(layer):
    return {k: v.detach().cpu().double().numpy() for k, v in layer.state_dict().items()}


@torch.no_grad()
def initialize(model):
    """Expand an unsharded, bias-free Llama in memory and return a manifest."""
    cfg = model.config
    layers = model.model.layers
    n = len(layers)
    if (cfg.model_type != "llama" or cfg.num_hidden_layers != n
            or cfg.attention_bias or cfg.mlp_bias):
        raise ValueError("Expected a bias-free Llama with consistent depth")
    if any(t.device.type != "cpu" or not t.is_floating_point() for t in model.parameters()):
        raise ValueError("Load the model on CPU with floating point weights")
    # Stage every inserted layer before changing the source stack. The adjacent
    # pairs always refer to the original layer ordering in Algorithm 1.
    new, plans, slots = [], {}, []
    for i, layer in enumerate(layers):
        new.append(layer)
        if i not in insertion_positions(n):
            continue
        diag = {}
        values = fuse_pair(numpy_state(layer), numpy_state(layers[i+1]), diagnostics=diag)
        block = copy.deepcopy(layer)
        block.load_state_dict({k: torch.from_numpy(v) for k, v in values.items()}, strict=True)
        if any(not torch.isfinite(t).all() for t in block.parameters()):
            raise ArithmeticError("Non-finite weight after casting")
        if (torch.count_nonzero(block.self_attn.o_proj.weight)
                or torch.count_nonzero(block.mlp.down_proj.weight)):
            raise ArithmeticError("Failed to zero both residual output projections")
        slots.append(len(new))
        plans[str(i)] = diag
        new.append(block)
    model.model.layers = torch.nn.ModuleList(new)
    cfg.num_hidden_layers = len(new)
    model.model.config = cfg
    model.requires_grad_(False)
    for k, layer in enumerate(new):
        # A copied attention module must not write to its source layer's KV slot.
        layer.self_attn.layer_idx = k
        layer.self_attn.config = cfg
        layer.mlp.config = cfg
        if k in slots:
            layer.requires_grad_(True)
    model.eval()
    return dict(original_depth=n, expanded_depth=len(new), reg=REG, relative_tolerance=TOL,
                max_iterations=MAX_ITER, source_left_indices=list(insertion_positions(n)),
                inserted_indices=slots, plans_by_source=plans, trained=False)


@torch.no_grad()
def logits(model, ids):
    out = model(input_ids=ids, use_cache=False).logits
    if not torch.isfinite(out).all():
        raise ArithmeticError("Non-finite probe logits")
    return out


def load(path):
    model, info = LlamaForCausalLM.from_pretrained(
        str(path), local_files_only=True, use_safetensors=True,
        dtype="auto", attn_implementation="eager", output_loading_info=True)
    if any(info.get(k) for k in ("missing_keys", "mismatched_keys", "unexpected_keys", "error_msgs")):
        raise ValueError(f"Checkpoint incompatible with LlamaForCausalLM: {info}")
    return model.eval()


def probe(model):
    ids = torch.arange(32).reshape(2, 16) % model.config.vocab_size
    before = logits(model, ids)
    result = initialize(model)
    after = logits(model, ids)
    result["probe"] = {"input_shape": list(ids.shape),
                       "max_abs_logit_change": (before - after).abs().max().item(),
                       "equal_logits": torch.equal(before, after)}
    if not result["probe"]["equal_logits"]:
        raise AssertionError(result["probe"])
    return result


def smoke():
    """Exercise save/load, forward passes and all eight simultaneous insertions."""
    torch.manual_seed(0)
    torch.set_num_threads(1)
    cfg = LlamaConfig(vocab_size=97, hidden_size=32, intermediate_size=64,
                      num_hidden_layers=16, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=128,
                      tie_word_embeddings=True, attention_bias=False, mlp_bias=False)
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp)/"base", Path(tmp)/"expanded"
        LlamaForCausalLM(cfg).save_pretrained(src, safe_serialization=True)
        model = load(src)
        original = list(model.model.layers)
        weights = [{k: v.clone() for k, v in layer.state_dict().items()} for layer in original]
        r = probe(model)
        slots = list(range(8, 24, 2))
        if (r["inserted_indices"] != slots or r["source_left_indices"] != list(range(7,15))
                or r["expanded_depth"] != 24 or len(r["plans_by_source"]) != 8):
            raise AssertionError("Incorrect insertion layout")
        j = 0
        for i, layer in enumerate(model.model.layers):
            if layer.self_attn.layer_idx != i or any(
                    p.requires_grad != (i in slots) for p in layer.parameters()):
                raise AssertionError("Unexpected cache layout or trainable parameters")
            if i not in slots:
                if layer is not original[j] or any(
                        not torch.equal(v, weights[j][k]) for k,v in layer.state_dict().items()):
                    raise AssertionError("Original parameters changed")
                j += 1
        model.save_pretrained(dst, safe_serialization=True)
        expanded = load(dst)
        ids = torch.arange(16).reshape(1, 16)
        expected = logits(load(src), ids)
        if len(expanded.model.layers) != 24 or not torch.equal(logits(expanded, ids), expected):
            raise AssertionError("Reloaded checkpoint failed identity test")
        with torch.no_grad():
            cached = expanded(ids[:, :15], use_cache=True).past_key_values
            last = expanded(ids[:, 15:], past_key_values=cached, use_cache=True).logits
            torch.testing.assert_close(last, expected[:, -1:], rtol=1e-5, atol=1e-6)
        print("Synthetic Llama, seed 0, original and expanded depths:", 16, 24)
        print("Inserted indices (zero-based):", slots)
        print("Probe shape:", r["probe"]["input_shape"])
        print("Maximum absolute logit change:", r["probe"]["max_abs_logit_change"])
        print("Original weights, output zeroing, save/reload and KV cache checks passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--source", type=Path, help="Local pretrained Llama directory")
    parser.add_argument("--output", type=Path, help="New directory for the initialized checkpoint")
    args = parser.parse_args()
    if args.smoke:
        if args.source or args.output:
            parser.error("--smoke does not accept checkpoint paths")
        return smoke()
    if not args.source or not args.source.is_dir() or not args.output:
        parser.error("supply --source EXISTING_DIR --output NEW_DIR or --smoke")
    if args.output.exists() or args.source.resolve() in args.output.resolve().parents:
        parser.error("choose a new output directory outside the source directory")
    model = load(args.source)
    r = probe(model)
    args.output.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(args.output, safe_serialization=True)
    (args.output/"initialization.json").write_text(json.dumps(r, indent=2, allow_nan=False)+"\n")
    print("Saved initialization. Use the source tokenizer. No training was run.")
    print(json.dumps(r["probe"], indent=2))


if __name__ == "__main__":
    main()
