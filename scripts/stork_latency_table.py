"""Latency table for the STORK paper (tab:latency) from every results/latency_*.json present.

Each GPU's main file is merged with its PixArt-only rerun (`latency_<gpu>_pixart.json`, after the bench's PixArt
conditioning fix). Ratios are 8-bit time / FP16 time at 4 images (CFG batch 8); < 1 means the 8-bit path is faster.
GEMM-only = sum of the model's linear-layer GEMMs replayed in isolation; end-to-end = one denoiser call,
torch.compile'd. Missing cells print as \\PH{--}.
usage: python scripts/stork_latency_table.py [--imgs 4]
"""
import argparse
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GPUS = [("h100", "H100 SXM"), ("gh200", "GH200"), ("gb200", "GB200")]
BBS = [("pixart_alpha", r"PixArt-$\alpha$", "0.67"), ("sdxl", "SDXL", "0.67"), ("sd15", "SD1.5", "0.57")]


def load(tag):
    runs, gemm = [], []
    for f in (f"latency_{tag}.json", f"latency_{tag}_pixart.json"):
        p = os.path.join(ROOT, "results", f)
        if os.path.exists(p):
            r = json.load(open(p))
            runs += r["runs"]
            gemm += r["gemm"]
    return runs, gemm


def cells(runs, gemm, bb, n):
    g = [x for x in gemm if x["backbone"] == bb and x["images"] == n]
    ms = {(x["variant"], x["mode"]): x["ms"] for x in runs if x["backbone"] == bb and x["images"] == n}
    out = []
    for v in ("int8", "fp8"):
        out.append(f"{g[-1][v + '_ratio']:.2f}" if g else None)
    for v in ("int8", "fp8"):
        a, b = ms.get((v, "compile")), ms.get(("fp16", "compile"))
        out.append(f"{a / b:.2f}" if a and b else None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--imgs", type=int, default=4)
    a = ap.parse_args()
    ph = r"\PH{--}"
    lines, have = [], []
    for tag, name in GPUS:
        runs, gemm = load(tag)
        if runs or gemm:
            have.append(name)
        for i, (bb, bname, model) in enumerate(BBS):
            c = [x if x is not None else ph for x in cells(runs, gemm, bb, a.imgs)]
            first = rf"\multirow{{3}}{{*}}{{{name}}}" if i == 0 else ""
            lines.append(f"{first} & {bname} & {c[0]} & {c[1]} & {c[2]} & {c[3]} & {model} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    body = "\n".join([r"\begin{tabular}{@{}llccccc@{}}", r"\toprule",
                      r" & & \multicolumn{2}{c}{GEMM-only} & \multicolumn{2}{c}{End-to-end (compiled)} & \\",
                      r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
                      r"GPU & Backbone & INT8 & FP8 & INT8 & FP8 & model \\", r"\midrule"] + lines + [r"\end{tabular}"])
    out = os.path.join(ROOT, "paper", "tables", "latency.tex")
    open(out, "w").write(body + "\n")
    print(body)
    print("GPUs with data:", have, "->", out)


if __name__ == "__main__":
    main()
