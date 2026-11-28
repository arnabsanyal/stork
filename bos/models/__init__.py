"""Backbone wrappers over Chameleon's loaders: f(x, t, cond, option) with CFG applied.

Chameleon entry points used (none of its quantization logic is copied or modified):
  (a) loading a calibrated model:
      SDXL  : ChameleonQuantizer.load_weight_quantization(weights) + .load_activation_lut(lut)
      PixArt: ChameleonDiTQuantizer.load_weight_quantization(weights)   (LUT embedded)
  (b) fake-quant dispatch: <layer>.fake_quant.forward(x, t)
      SDXL  : DynamicTimestepFakeQuantize (static per-bucket scale, on the layer OUTPUT)
      PixArt: ChameleonDiTDynamicQuantize (per-tensor dynamic scale, on the layer INPUT)
  (c) bucket lookup: <layer>.set_timestep(t); bucket = min(int(t) // bucket_size, B - 1)

Hook added here: each quant layer's fake_quant.forward is wrapped per instance so the
activation option can be switched per call ("chameleon_a8" = Chameleon's own LUT path;
"mxfp8"/"mxfp6"/"mxfp4" = bos.formats simulators on the same tensor). "fp" evaluates
the unquantized FP16 network via Chameleon's own `quantized = False` switch.
"""
from __future__ import annotations

import importlib
import json
import os
import sys
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from bos.formats import E2M1, E2M3, E3M2, E4M3, mx_quantize
from bos.solvers import RectifiedFlow, VPDiscrete

CHAMELEON_ROOT = os.environ.get("CHAMELEON_ROOT", "third_party/Chameleon")
SD_ROOT = os.environ.get("SD_MODEL_ROOT", "models")

BACKBONES = {
    "sdxl": dict(model_id="stabilityai/stable-diffusion-xl-base-1.0", param="eps", cfg=7.5,
                 latent=(4, 128, 128), code="src/sdxl-chameleon/generation"),
    "pixart_alpha": dict(model_id="PixArt-alpha/PixArt-XL-2-1024-MS", param="eps", cfg=4.5,
                         latent=(4, 128, 128), code="src/chameleon-dit/generation"),
    # SD1.5 / SD2.1-base UNets on Chameleon's SDXL quantizer via bos.models.sd_unet (option A, 2026-11-23)
    "sd15": dict(model_id=os.path.join(SD_ROOT, "sd15/sd-v1-5"), param="eps", cfg=7.5,
                 latent=(4, 64, 64), code="src/sdxl-chameleon/generation", family="sd"),
    "sd21b": dict(model_id=os.path.join(SD_ROOT, "sd2/sd-2-1-base"), param="eps", cfg=7.5,
                  latent=(4, 64, 64), code="src/sdxl-chameleon/generation", family="sd"),
    "ds8": dict(model_id=os.path.join(SD_ROOT, "sd15/dreamshaper-8"), param="eps", cfg=7.5,
                latent=(4, 64, 64), code="src/sdxl-chameleon/generation", family="sd"),
    "rv51": dict(model_id=os.path.join(SD_ROOT, "sd15/realistic-vision-v5.1"), param="eps", cfg=7.5,
                 latent=(4, 64, 64), code="src/sdxl-chameleon/generation", family="sd"),
    "sd35_medium": dict(model_id="stabilityai/stable-diffusion-3.5-medium", param="v", cfg=4.5,
                        latent=(16, 128, 128), code=None),
}

MX_FMT = {"mxfp8": E4M3, "mxfp6": E2M3, "mxfp6_e2m3": E2M3, "mxfp6_e3m2": E3M2, "mxfp4": E2M1}


class _OptionState:
    option: str = "chameleon_a8"
    mx_scale: str = "ocp"
    pin_shortcut: bool = True


class ChameleonBackbone:
    """One backbone at one weight bit-width, with per-call activation options."""

    def __init__(self, backbone: str, wbits: int, artifacts: dict, device="cuda",
                 mx_scale="ocp", pin_shortcut=True, mxfp6_variant="e2m3", chunk=8, fp32=False,
                 guidance=None):
        self.backbone, self.wbits, self.device = backbone, wbits, device
        spec = BACKBONES[backbone]
        self.param, self.cfg_scale, self.latent_shape = spec["param"], spec["cfg"], spec["latent"]
        self.state = _OptionState()
        self.state.mx_scale, self.state.pin_shortcut = mx_scale, pin_shortcut
        self.mxfp6_variant = mxfp6_variant
        self.chunk = chunk
        if spec["code"] is None:
            raise NotImplementedError(f"no Chameleon path for {backbone}")
        code_dir = os.path.join(CHAMELEON_ROOT, spec["code"])
        sys.path.insert(0, code_dir)
        self.unet = backbone == "sdxl" or spec.get("family") == "sd"
        if spec.get("family") == "sd":
            from bos.models.sd_unet import make_sd_quantizer
            mod = importlib.import_module("chameleon_quant")
            Q = make_sd_quantizer(mod, spec["latent"][1])
            q = Q(model_id=spec["model_id"], device=device, weight_bits=wbits, num_buckets=10)
            q.load_weight_quantization(artifacts["weights"])
            if artifacts.get("lut"):
                q.load_activation_lut(artifacts["lut"])
            self.net = q.pipe.unet
            self.shortcut = [bool(getattr(l, "is_shortcut", False)) for l in q.quant_layers]
        elif backbone == "sdxl":
            mod = importlib.import_module("chameleon_quant")
            q = mod.ChameleonQuantizer(model_id=spec["model_id"], device=device, weight_bits=wbits, num_buckets=10)
            q.load_weight_quantization(artifacts["weights"])
            q.load_activation_lut(artifacts["lut"])
            self.net = q.pipe.unet
            self.shortcut = [bool(getattr(l, "is_shortcut", False)) for l in q.quant_layers]
        else:
            mod = importlib.import_module("chameleon_dit_quant")
            q = mod.ChameleonDiTQuantizer(model_id=spec["model_id"], device=device, weight_bits=wbits, num_buckets=10)
            q.load_weight_quantization(artifacts["weights"])
            self.net = q.pipe.transformer
            self.shortcut = [False] * len(q.quant_layers)
        self.quantizer, self.pipe = q, q.pipe
        self.layers = q.quant_layers
        self.num_buckets = self.layers[0].fake_quant.num_buckets
        self.bucket_size = self.layers[0].fake_quant.bucket_size
        sc = self.pipe.scheduler.config
        if backbone == "sd35_medium":
            self.sched = RectifiedFlow()
        elif sc.beta_schedule == "scaled_linear":
            self.sched = VPDiscrete.scaled_linear(sc.beta_start, sc.beta_end, sc.num_train_timesteps)
        else:
            self.sched = VPDiscrete.linear(sc.beta_start, sc.beta_end, sc.num_train_timesteps)
        self._install_option_hooks()
        p8 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                          "data", "chameleon_artifacts", f"{backbone}_w{wbits}_int8s.json")
        if os.path.exists(p8):   # static INT8 baseline (scripts/calib_int8s.py)
            for k, (lo, hi) in json.load(open(p8))["range"].items():
                lo, hi = min(lo, 0.0), max(hi, 0.0)
                sc = max((hi - lo) / 255.0, 1e-8)
                self.state.int8s[int(k)] = (sc, float(round(-lo / sc)))
        self.net.eval()
        self.fp32 = fp32
        if fp32:  # removes the fp16 rounding floor (G2 diagnostic); quantized weight buffers are cast too
            self.net.float()
        if guidance is not None:
            self.cfg_scale = guidance

    # ------------------------------------------------------------------ hooks
    def _install_option_hooks(self):
        st = self.state
        st.rng, st.int8s = {}, {}
        for i, (layer, is_sc) in enumerate(zip(self.layers, self.shortcut)):
            fq = layer.fake_quant
            orig = fq.forward

            def fwd(x, t, _orig=orig, _sc=is_sc, _i=i):
                o = st.option
                if o == "chameleon_a8" or (_sc and st.pin_shortcut):
                    return _orig(x, t)
                if o == "a16":
                    return x
                if o == "rec":   # calibration for int8s: running min/max over all timesteps and prompts
                    lo, hi = float(x.amin()), float(x.amax())
                    a, b = st.rng.get(_i, (lo, hi))
                    st.rng[_i] = (min(a, lo), max(b, hi))
                    return x
                if o == "int8s":  # static per-tensor asymmetric INT8, one scale for all timesteps (naive PTQ)
                    sc, zp = st.int8s[_i]
                    xf = x.float()
                    q = torch.clamp(torch.round(xf / sc) + zp, 0.0, 255.0)
                    return ((q - zp) * sc).to(x.dtype)
                fmt = MX_FMT[o if o != "mxfp6" else f"mxfp6_{self.mxfp6_variant}"]
                return mx_quantize(x, fmt, block=32, scale=st.mx_scale)

            fq.forward = fwd

    def bucket(self, t: float) -> int:
        return min(int(t) // self.bucket_size, self.num_buckets - 1)

    def _set_mode(self, option: str, t: float):
        q = option != "fp"
        self.state.option = option if q else "chameleon_a8"
        ti = int(t)
        for l in self.layers:
            l.quantized = q
            l.set_timestep(ti)

    # ------------------------------------------------------------------ conditioning
    @torch.no_grad()
    def encode(self, prompts):
        """Per-prompt conditioning, uncond first. Returns a dict of tensors with batch = len(prompts)."""
        c = self._encode(prompts)
        if self.fp32:
            c = {k: (v.float() if v.is_floating_point() else v) for k, v in c.items()}
        return c

    def _encode(self, prompts):
        p = self.pipe
        if self.backbone == "sdxl":
            pe, ne, pp, npool = p.encode_prompt(prompts, device=self.device, num_images_per_prompt=1,
                                                do_classifier_free_guidance=True)
            H = self.latent_shape[1] * 8
            tid = torch.tensor([[H, H, 0, 0, H, H]], device=self.device, dtype=pe.dtype).repeat(len(prompts), 1)
            return dict(c=pe, u=ne, cp=pp, up=npool, tid=tid)
        if self.unet:   # SD1.x / SD2.x: one text encoder, no added conditioning
            pe, ne = p.encode_prompt(prompts, device=self.device, num_images_per_prompt=1,
                                     do_classifier_free_guidance=True)
            return dict(c=pe, u=ne)
        pe, pm, ne, nm = p.encode_prompt(prompts, do_classifier_free_guidance=True, device=self.device)
        H = float(self.latent_shape[1] * 8)
        n = len(prompts)
        res = torch.tensor([[H, H]], device=self.device, dtype=pe.dtype).repeat(n, 1)
        ar = torch.tensor([[1.0]], device=self.device, dtype=pe.dtype).repeat(n, 1)
        return dict(c=pe, cm=pm, u=ne, um=nm, res=res, ar=ar)

    @staticmethod
    def take(cond, idx):
        return {k: v[idx] for k, v in cond.items()}

    # ------------------------------------------------------------------ network
    def _net(self, x2, t, c2):
        tt = torch.full((x2.shape[0],), float(t), device=self.device, dtype=torch.float32)
        if self.backbone == "sdxl":
            return self.net(x2, tt, encoder_hidden_states=c2["e"],
                            added_cond_kwargs={"text_embeds": c2["p"], "time_ids": c2["tid"]}).sample
        if self.unet:
            return self.net(x2, tt, encoder_hidden_states=c2["e"]).sample
        out = self.net(x2, encoder_hidden_states=c2["e"], encoder_attention_mask=c2["m"], timestep=tt,
                       added_cond_kwargs={"resolution": c2["res"], "aspect_ratio": c2["ar"]}).sample
        return out[:, : self.latent_shape[0]]  # drop learned-sigma channels

    @torch.no_grad()
    def f(self, x, t, cond, option="chameleon_a8", guidance=None, chunk=None):
        """Guided native prediction (eps or v) at time t for a batch x with per-sample cond."""
        g = self.cfg_scale if guidance is None else guidance
        self._set_mode(option, t)
        # PixArt's per-tensor dynamic scale spans the whole call: quantized calls go one
        # prompt (one CFG pair) at a time, as in Chameleon's batch-size-1 runtime.
        ch = chunk or (1 if (not self.unet and option != "fp") else self.chunk)
        outs = []
        dt = self.net.dtype
        for s in range(0, x.shape[0], ch):
            xb = x[s:s + ch].to(dt)
            cb = {k: v[s:s + ch] for k, v in cond.items()}
            x2 = torch.cat([xb, xb])
            if self.backbone == "sdxl":
                c2 = dict(e=torch.cat([cb["u"], cb["c"]]), p=torch.cat([cb["up"], cb["cp"]]),
                          tid=torch.cat([cb["tid"], cb["tid"]]))
            elif self.unet:
                c2 = dict(e=torch.cat([cb["u"], cb["c"]]))
            else:
                c2 = dict(e=torch.cat([cb["u"], cb["c"]]), m=torch.cat([cb["um"], cb["cm"]]),
                          res=torch.cat([cb["res"], cb["res"]]), ar=torch.cat([cb["ar"], cb["ar"]]))
            o = self._net(x2, t, c2).float()
            u, c = o.chunk(2)
            outs.append(u + g * (c - u) if g != 1.0 else c)
        return torch.cat(outs)

    @torch.no_grad()
    def f_cond(self, x, t, cond, option):
        """Conditional output without CFG (forward-marginal table)."""
        self._set_mode(option, t)
        ch = 1 if (not self.unet and option != "fp") else self.chunk
        outs = []
        for s in range(0, x.shape[0], ch):
            cb = {k: v[s:s + ch] for k, v in cond.items()}
            xb = x[s:s + ch].to(self.net.dtype)
            if self.backbone == "sdxl":
                c2 = dict(e=cb["c"], p=cb["cp"], tid=cb["tid"])
            elif self.unet:
                c2 = dict(e=cb["c"])
            else:
                c2 = dict(e=cb["c"], m=cb["cm"], res=cb["res"], ar=cb["ar"])
            outs.append(self._net(xb, t, c2).float())
        return torch.cat(outs)

    @torch.no_grad()
    def decode(self, z):
        vae = self.pipe.vae
        if self.backbone == "sdxl" and vae.dtype == torch.float16:
            vae = vae.to(torch.float32)  # SDXL VAE overflows in fp16
        # one image at a time: a batched fp32 1024^2 decode peaks at ~30 GB
        img = torch.cat([vae.decode(z[i:i + 1].to(vae.dtype) / vae.config.scaling_factor).sample.float()
                         for i in range(z.shape[0])])
        return (img.clamp(-1, 1) + 1) / 2
