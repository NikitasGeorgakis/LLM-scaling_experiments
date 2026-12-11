"""Optimal-Transport Barycentric Layer Insertion (OT-BLI) experiments.

Reference implementation of the paper described in the top-level README.md of
the repository. Section and equation numbers in the comments of this package
follow the original specification of the method; that README maps them to the
paper.
"""
__version__ = "0.2.0"  # multi-architecture: GPT-NeoX, GPT-2, SwiGLU (gauge-fixed) + hardened Kuma pipeline


def load_model(name: str, device: str = "cuda", revision: str = None,
               dtype=None):
    """Load any supported CausalLM in float32 (Section 6.1) together with its
    own tokenizer: GPT-NeoX/Pythia, GPT-2, and Llama-family gated models
    (Llama / Mistral / TinyLlama / Qwen2-style). `revision` selects an
    intermediate training checkpoint where the hub provides one (e.g. Pythia
    'step512' ... 'step143000' for the Section-6.5 trajectory)."""
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    kw = {"torch_dtype": dtype if dtype is not None else torch.float32}
    if revision is not None:
        kw["revision"] = revision
    model = AutoModelForCausalLM.from_pretrained(name, **kw).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    tok = AutoTokenizer.from_pretrained(name, **({"revision": revision} if revision else {}))
    return model, tok


def load_pythia(*args, **kwargs):
    """Backward-compatible alias of load_model."""
    return load_model(*args, **kwargs)
