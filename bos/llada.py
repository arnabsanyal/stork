"""Load LLaDA (masked diffusion LM) without transformers' from_pretrained.

LLaDA's remote code predates transformers 5, whose loader calls hooks the class does not implement
(`all_tied_weights_keys`, `tie_weights(missing_keys=...)`). We build LLaDA's own class from its config and load the
safetensors shards directly with strict key matching, so no loader logic touches the weights.
"""
from __future__ import annotations

import glob
import os

import torch

MASK_ID = 126336


def load_llada(repo: str = "GSAI-ML/LLaDA-8B-Base", device: str = "cuda", dtype=torch.bfloat16):
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoTokenizer
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    path = snapshot_download(repo)
    cfg = AutoConfig.from_pretrained(path, trust_remote_code=True)
    cls = get_class_from_dynamic_module(cfg.auto_map["AutoModel"], path)
    prev = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        model = cls(cfg)                              # parameters are built on CPU, uninitialized
    finally:
        torch.set_default_dtype(prev)
    sd = {}
    for f in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
        sd.update(load_file(f))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.endswith(("inv_freq", "rotary_emb.cos", "rotary_emb.sin"))]
    if missing or unexpected:
        raise RuntimeError(f"LLaDA weights do not match the model: missing {missing[:5]}, unexpected {unexpected[:5]}")
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    return model.to(device).eval(), tok


def logits(model, input_ids: torch.Tensor) -> torch.Tensor:
    """Bypass the HF wrapper's forward (it reads config fields that transformers 5 removed)."""
    return model.model(input_ids=input_ids).logits


# Names to leave unperturbed: the output head (model.transformer.ff_out; the per-block MLP down-projections are
# model.transformer.blocks.N.ff_out and ARE perturbed) and the token embedding.
SKIP = ("transformer.ff_out", "wte")
