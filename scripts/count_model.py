"""Count per-layer MACs / activation elements / params of a backbone (one batch-1 forward, FP16).

Layers are marked quantized iff Chameleon's weight artifact quantizes them. Attention BMMs
(QK^T and AV) are counted as unquantized fp16 FLOPs. Writes tables/{backbone}_modelstat.json.
"""
import argparse
import json
import os
import sys

import torch
import torch.nn as nn
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bos.models import BACKBONES  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--backbone", required=True)
args = ap.parse_args()
spec = BACKBONES[args.backbone]
M = yaml.safe_load(open(os.path.join(ROOT, "configs", "paths.yaml")))
qnames = set(json.load(open(M["CHAMELEON_ARTIFACTS"][args.backbone]["w8"]["weights"]))["layers"].keys())

if spec.get("family") == "sd":   # SD1.x / SD2.x UNet (option A backbones)
    from diffusers import UNet2DConditionModel
    try:
        net = UNet2DConditionModel.from_pretrained(spec["model_id"], subfolder="unet", torch_dtype=torch.float16,
                                                   variant="fp16").cuda()
    except (OSError, ValueError):
        net = UNet2DConditionModel.from_pretrained(spec["model_id"], subfolder="unet", torch_dtype=torch.float16).cuda()
    x = torch.randn(1, *spec["latent"], device="cuda", dtype=torch.float16)
    ed_ = net.config.cross_attention_dim
    run = lambda: net(x, torch.tensor([500.0], device="cuda"),
                      encoder_hidden_states=torch.randn(1, 77, ed_, device="cuda", dtype=torch.float16))
elif args.backbone == "sdxl":
    from diffusers import UNet2DConditionModel
    net = UNet2DConditionModel.from_pretrained(spec["model_id"], subfolder="unet", torch_dtype=torch.float16,
                                               variant="fp16").cuda()
    x = torch.randn(1, *spec["latent"], device="cuda", dtype=torch.float16)
    run = lambda: net(x, torch.tensor([500.0], device="cuda"),
                      encoder_hidden_states=torch.randn(1, 77, 2048, device="cuda", dtype=torch.float16),
                      added_cond_kwargs={"text_embeds": torch.randn(1, 1280, device="cuda", dtype=torch.float16),
                                         "time_ids": torch.tensor([[1024, 1024, 0, 0, 1024, 1024.]], device="cuda",
                                                                  dtype=torch.float16)})
else:
    from diffusers import PixArtTransformer2DModel
    net = PixArtTransformer2DModel.from_pretrained(spec["model_id"], subfolder="transformer",
                                                   torch_dtype=torch.float16).cuda()
    x = torch.randn(1, *spec["latent"], device="cuda", dtype=torch.float16)
    run = lambda: net(x, encoder_hidden_states=torch.randn(1, 120, 4096, device="cuda", dtype=torch.float16),
                      encoder_attention_mask=torch.ones(1, 120, device="cuda"), timestep=torch.tensor([500.0], device="cuda"),
                      added_cond_kwargs={"resolution": torch.tensor([[1024., 1024.]], device="cuda", dtype=torch.float16),
                                         "aspect_ratio": torch.tensor([[1.]], device="cuda", dtype=torch.float16)})

layers, hooks, attn_flops = [], [], [0.0]


def lin_hook(name):
    def h(mod, inp, out):
        a = inp[0]
        if isinstance(mod, nn.Linear):
            macs = a.numel() // a.shape[-1] * mod.in_features * mod.out_features
        else:
            macs = out.numel() * (mod.in_channels // mod.groups) * int(torch.tensor(mod.kernel_size).prod())
        layers.append(dict(name=name, macs=int(macs), act_in=int(a.numel()), params=int(mod.weight.numel()),
                           quantized=name in qnames))
    return h


def attn_hook(mod, args_, kwargs, out):
    hs = args_[0] if args_ else kwargs["hidden_states"]
    enc = kwargs.get("encoder_hidden_states")
    B = hs.shape[0]
    Lq = hs.shape[1] if hs.dim() == 3 else hs.shape[2] * hs.shape[3]
    Lk = enc.shape[1] if enc is not None else Lq
    inner = mod.to_q.out_features
    attn_flops[0] += 2 * 2.0 * B * Lq * Lk * inner  # QK^T and AV


from diffusers.models.attention_processor import Attention  # noqa: E402

for name, m in net.named_modules():
    if isinstance(m, (nn.Linear, nn.Conv2d)):
        hooks.append(m.register_forward_hook(lin_hook(name)))
    if isinstance(m, Attention):
        hooks.append(m.register_forward_hook(attn_hook, with_kwargs=True))
with torch.no_grad():
    run()
q = [l for l in layers if l["quantized"]]
out = dict(backbone=args.backbone, layers=layers, other_flops=attn_flops[0] + 2.0 * sum(l["macs"] for l in layers if not l["quantized"]),
           n_quantized=len(q), n_layers=len(layers), quantized_macs=sum(l["macs"] for l in q),
           missing=sorted(qnames - {l["name"] for l in layers}))
os.makedirs(os.path.join(ROOT, "tables"), exist_ok=True)
json.dump(out, open(os.path.join(ROOT, "tables", f"{args.backbone}_modelstat.json"), "w"))
print({k: v for k, v in out.items() if k != "layers"} | {"missing": len(out["missing"])})
