"""Measured denoiser latency: FP16 vs real W8A8 INT8 (torch._int_mm) vs real FP8 E4M3 (torch._scaled_mm) on the GPU
this runs on (checks the simulated cost ratio 8-bit/FP16 = 4/6 used for B200).

Every nn.Linear (and 1x1 conv in UNets) with enough rows is swapped for a quantized module that quantizes its input
dynamically (per-token absmax for INT8, per-tensor amax for FP8) and runs a native low-precision GEMM with
per-output-channel (INT8) or per-tensor (FP8) weight scales. 3x3 convs, attention matmuls (SDPA) and norms stay
FP16, so the end-to-end number is what a GEMM-only deployment gets. Quantizer overhead is included. Each variant is
timed eager and torch.compile'd (default mode). Batch = 2 x images (CFG).
usage: python scripts/bench_latency.py <out.json> [backbones=pixart_alpha,sdxl,sd15] [images=1,4]
"""
import json
import os
import sys
import time
import traceback

import torch
import torch.nn as nn
import torch.nn.functional as F

OUT = sys.argv[1]
BBS = (sys.argv[2] if len(sys.argv) > 2 else "pixart_alpha,sdxl,sd15").split(",")
IMGS = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "1,4").split(",")]
SD_ROOT = os.environ.get("SD_MODEL_ROOT", "models")
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = True
RES = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "runs": [], "gemm": [], "errors": []}


def save():
    json.dump(RES, open(OUT, "w"), indent=1)


class Int8Linear(nn.Module):
    def __init__(self, lin):
        super().__init__()
        w = lin.weight.detach().float().reshape(lin.weight.shape[0], -1)
        s = w.abs().amax(1, keepdim=True).clamp(min=1e-8) / 127
        self.register_buffer("wq", torch.round(w / s).clamp(-127, 127).to(torch.int8).contiguous())   # (N, K)
        self.register_buffer("sw", s.t().contiguous().half())                     # (1, N)
        self.bias = None if lin.bias is None else nn.Parameter(lin.bias.detach().half(), requires_grad=False)
        self.N, self.K = w.shape

    def forward(self, x):
        sh = x.shape
        x2 = x.reshape(-1, self.K)
        if x2.shape[0] <= 16:
            y = x2 @ (self.wq.half() * self.sw.t()).t()
        else:
            sx = x2.abs().amax(1, keepdim=True).float().clamp(min=1e-8) / 127
            xq = torch.round(x2.float() / sx).clamp(-127, 127).to(torch.int8)
            y = (torch._int_mm(xq, self.wq.t()).float() * sx).half() * self.sw
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*sh[:-1], self.N)


class Fp8Linear(nn.Module):
    def __init__(self, lin):
        super().__init__()
        w = lin.weight.detach().float().reshape(lin.weight.shape[0], -1)
        s = (w.abs().amax() / 448).clamp(min=1e-12)
        self.register_buffer("wq", (w / s).to(torch.float8_e4m3fn))             # (N, K) row-major
        self.register_buffer("sw", s.reshape(()).float())
        self.bias = None if lin.bias is None else nn.Parameter(lin.bias.detach().half(), requires_grad=False)
        self.N, self.K = w.shape

    def forward(self, x):
        sh = x.shape
        x2 = x.reshape(-1, self.K)
        if x2.shape[0] <= 16:
            y = x2 @ (self.wq.half() * self.sw.half()).t()
            if self.bias is not None:
                y = y + self.bias
        else:
            sx = (x2.abs().amax().float() / 448).clamp(min=1e-12)
            xq = (x2.float() / sx).to(torch.float8_e4m3fn)
            y = torch._scaled_mm(xq, self.wq.t(), scale_a=sx, scale_b=self.sw, bias=self.bias, out_dtype=torch.float16)
        return y.reshape(*sh[:-1], self.N)


class Conv1x1(nn.Module):
    """1x1 conv as a linear over channels (NCHW -> NHWC -> linear -> NCHW)."""
    def __init__(self, conv, Q):
        super().__init__()
        lin = nn.Linear(conv.in_channels, conv.out_channels, bias=conv.bias is not None)
        lin.weight.data = conv.weight.data.reshape(conv.out_channels, -1)
        if conv.bias is not None:
            lin.bias.data = conv.bias.data
        self.q = Q(lin)

    def forward(self, x):
        return self.q(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


def quantize(model, Q):
    n = 0
    for name, m in list(model.named_modules()):
        for cn, c in list(m.named_children()):
            if isinstance(c, nn.Linear) and c.in_features % 16 == 0 and c.out_features % 16 == 0:
                setattr(m, cn, Q(c)); n += 1
            elif isinstance(c, nn.Conv2d) and c.kernel_size == (1, 1) and c.groups == 1 and c.stride == (1, 1) \
                    and c.in_channels % 16 == 0 and c.out_channels % 16 == 0:
                setattr(m, cn, Conv1x1(c, Q)); n += 1
    return n


def load(bb):
    try:
        from diffusers import PixArtTransformer2DModel, UNet2DConditionModel
    except Exception:   # diffusers' lazy import can fail once on optional deps; retry succeeds
        from diffusers import PixArtTransformer2DModel, UNet2DConditionModel
    if bb == "pixart_alpha":
        m = PixArtTransformer2DModel.from_pretrained("PixArt-alpha/PixArt-XL-2-1024-MS", subfolder="transformer",
                                                     torch_dtype=torch.float16)
        def inputs(B):
            return dict(hidden_states=torch.randn(B, 4, 128, 128, device=dev, dtype=torch.float16),
                        encoder_hidden_states=torch.randn(B, 120, 4096, device=dev, dtype=torch.float16),
                        timestep=torch.full((B,), 500, device=dev),
                        added_cond_kwargs={"resolution": torch.tensor([[1024., 1024.]], device=dev, dtype=torch.float16).repeat(B, 1),
                                           "aspect_ratio": torch.tensor([[1.]], device=dev, dtype=torch.float16).repeat(B, 1)},
                        return_dict=False)
    elif bb == "sdxl":
        m = UNet2DConditionModel.from_pretrained("stabilityai/stable-diffusion-xl-base-1.0", subfolder="unet",
                                                 torch_dtype=torch.float16, variant="fp16")
        def inputs(B):
            return dict(sample=torch.randn(B, 4, 128, 128, device=dev, dtype=torch.float16),
                        timestep=torch.full((B,), 500, device=dev),
                        encoder_hidden_states=torch.randn(B, 77, 2048, device=dev, dtype=torch.float16),
                        added_cond_kwargs={"text_embeds": torch.randn(B, 1280, device=dev, dtype=torch.float16),
                                           "time_ids": torch.randn(B, 6, device=dev, dtype=torch.float16)},
                        return_dict=False)
    else:
        try:
            m = UNet2DConditionModel.from_pretrained(os.path.join(SD_ROOT, "sd15/sd-v1-5"), subfolder="unet",
                                                     torch_dtype=torch.float16, variant="fp16")
        except (OSError, ValueError):
            m = UNet2DConditionModel.from_pretrained(os.path.join(SD_ROOT, "sd15/sd-v1-5"), subfolder="unet",
                                                     torch_dtype=torch.float16)
        def inputs(B):
            return dict(sample=torch.randn(B, 4, 64, 64, device=dev, dtype=torch.float16),
                        timestep=torch.full((B,), 500, device=dev),
                        encoder_hidden_states=torch.randn(B, 77, 768, device=dev, dtype=torch.float16),
                        return_dict=False)
    return m.to(dev).eval(), inputs


@torch.inference_mode()
def timeit(fn, kw, warm=5, it=20):
    for _ in range(warm):
        fn(**kw)
    torch.cuda.synchronize()
    ts = []
    for _ in range(it):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(**kw); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    ts.sort()
    return ts[len(ts) // 2]


@torch.inference_mode()
def gemm_bench(bb, model, B, shapes_seen):
    """Per-layer GEMM microbenchmark over the model's linear shapes (M = tokens x B)."""
    shapes = {}
    hooks = []
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear):
            def hook(mod, i, o, name=name):
                shapes.setdefault(name, (i[0].reshape(-1, mod.in_features).shape[0], mod.in_features, mod.out_features))
            hooks.append(m.register_forward_hook(hook))
    _, inputs = shapes_seen
    model(**inputs(B))
    for h in hooks:
        h.remove()
    tot = {"fp16": 0.0, "int8": 0.0, "fp8": 0.0}
    for (M, K, N), cnt in _count(shapes.values()).items():
        if M <= 16 or K % 16 or N % 16:
            continue
        a = torch.randn(M, K, device=dev, dtype=torch.float16); w = torch.randn(N, K, device=dev, dtype=torch.float16)
        ai = torch.randint(-127, 127, (M, K), device=dev, dtype=torch.int8)
        wi = torch.randint(-127, 127, (N, K), device=dev, dtype=torch.int8)
        a8, w8 = a.to(torch.float8_e4m3fn), w.to(torch.float8_e4m3fn)
        one = torch.ones((), device=dev)
        t16 = timeit(lambda: a @ w.t(), {}, 3, 10)
        ti8 = timeit(lambda: torch._int_mm(ai, wi.t()), {}, 3, 10)
        try:
            tf8 = timeit(lambda: torch._scaled_mm(a8, w8.t(), scale_a=one, scale_b=one, out_dtype=torch.float16), {}, 3, 10)
        except RuntimeError:
            tf8 = float("nan")
        tot["fp16"] += cnt * t16; tot["int8"] += cnt * ti8; tot["fp8"] += cnt * tf8
    RES["gemm"].append(dict(backbone=bb, images=B // 2, ms=tot, int8_ratio=tot["int8"] / tot["fp16"],
                            fp8_ratio=tot["fp8"] / tot["fp16"]))
    print("GEMM", RES["gemm"][-1], flush=True)
    save()


def _count(xs):
    c = {}
    for x in xs:
        c[x] = c.get(x, 0) + 1
    return c


for bb in BBS:
    for variant in ("fp16", "int8", "fp8"):
        try:
            model, inputs = load(bb)
            nq = 0
            if variant == "fp16" and IMGS:
                for n in IMGS:
                    try:
                        gemm_bench(bb, model, 2 * n, (model, inputs))
                    except Exception:
                        RES["errors"].append(dict(backbone=bb, stage="gemm", err=traceback.format_exc()[-800:]))
            if variant != "fp16":
                nq = quantize(model, Int8Linear if variant == "int8" else Fp8Linear)
            for comp in ("eager", "compile"):
                fn = model if comp == "eager" else torch.compile(model)
                for n in IMGS:
                    try:
                        t0 = time.time()
                        ms = timeit(fn, inputs(2 * n))
                        RES["runs"].append(dict(backbone=bb, variant=variant, mode=comp, images=n, ms=ms,
                                                n_quantized_layers=nq, wall_s=time.time() - t0))
                        print(f"{bb:12s} {variant:5s} {comp:7s} imgs={n} {ms:8.2f} ms  (q layers {nq})", flush=True)
                    except Exception:
                        RES["errors"].append(dict(backbone=bb, variant=variant, mode=comp, images=n,
                                                  err=traceback.format_exc()[-800:]))
                        print("ERROR", bb, variant, comp, n, traceback.format_exc()[-300:], flush=True)
                    save()
            del model, fn
            torch._dynamo.reset()
            torch.cuda.empty_cache()
        except Exception:
            RES["errors"].append(dict(backbone=bb, variant=variant, err=traceback.format_exc()[-800:]))
            print("ERROR", bb, variant, traceback.format_exc()[-300:], flush=True)
            save()
# summary ratios
for bb in BBS:
    for comp in ("eager", "compile"):
        for n in IMGS:
            r = {x["variant"]: x["ms"] for x in RES["runs"] if x["backbone"] == bb and x["mode"] == comp and x["images"] == n}
            if "fp16" in r:
                print(f"SUMMARY {bb:12s} {comp:7s} imgs={n}  " + "  ".join(f"{v}/fp16={r[v] / r['fp16']:.3f}"
                                                                        for v in ("int8", "fp8") if v in r))
save()
