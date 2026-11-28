"""Cost-model derivation table for the STORK paper (tab:cost-math), from tables/<bb>_modelstat.json and bos.cost.

Per guided evaluation (CFG pair, batch 2) on the B200 roofline: t_o = max(t_compute, t_memory). Every case here is
compute-bound, so t_o = q / P_o + f / P_16, with q the quantized GEMM FLOPs, f the attention-BMM + unquantized FLOPs,
and P_o the tensor-core rate of class max(w, a). With phi = (q / P_8) / (q / P_8 + f / P_16), the share of an A8
call spent in quantized GEMMs: cost/A8 = 1 + phi (FP16), 1 (A8, MXFP6, MXFP4 at W8), 1 - phi/2 (MXFP4 at W4).
Units c = round(4 cost/A8); K = floor(B / c) at B = 40.
usage: python scripts/cost_table.py
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bos.cost import DEVICES, LayerStat, ModelStat, eval_cost  # noqa: E402

BBS = [("pixart_alpha", r"PixArt-$\alpha$"), ("sdxl", "SDXL"), ("sd15", r"SD1.5$^\dagger$")]
ROWS = [("fp16", 4, "FP16", "W4A16", 16), ("chameleon_a8", 4, "A8", "W4A8", 8), ("mxfp6", 4, "MXFP6", "W4A6", 6),
        ("mxfp4", 4, "MXFP4", "W4A4", 4), ("mxfp4", 8, "MXFP4", "W8A4", 8)]
B, RES = 40, 4


def stat(bb):
    ms = json.load(open(os.path.join(ROOT, "tables", f"{bb}_modelstat.json")))
    return ModelStat([LayerStat(**{k: l[k] for k in ("name", "macs", "act_in", "params", "quantized")})
                      for l in ms["layers"]], ms.get("other_flops", 0.0), ms.get("other_bytes", 0.0))


def main():
    P = DEVICES["b200"]["peak"]
    lines, check = [], []
    for bb, name in BBS:
        st = stat(bb)
        q, f = 2.0 * st.qmacs * 2, st.other_flops * 2          # FLOPs per CFG pair
        a8 = eval_cost(st, "chameleon_a8", 4)
        phi = (q / P[8]) / (q / P[8] + f / P[16])
        lines.append(rf"\multicolumn{{10}}{{@{{}}l}}{{\textit{{{name}}}: $q={q / 1e12:.3f}$ TFLOP, $f={f / 1e12:.3f}$ TFLOP"
                     rf" per CFG pair, $\phi={phi:.3f}$}} \\")
        for o, w, oname, wa, cls in ROWS:
            c = eval_cost(st, o, w)
            rel = c["seconds"] / a8["seconds"]
            closed = 1 + phi if cls == 16 else (1 - phi / 2 if cls == 4 else 1.0)
            assert c["bound"] == "compute" and abs(rel - closed) < 1e-9, (bb, o, w)
            u = max(1, round(rel * RES))
            lines.append(f" & {oname} & {wa} & {cls} & {P[cls]:.0f} & {c['t_compute'] * 1e3:.2f} & "
                         f"{c['t_memory'] * 1e3:.2f} & {rel:.3f} & {rel * RES:.2f} $\\to$ \\textbf{{{u}}} & {B // u} \\\\")
            check.append((bb, oname, w, round(rel, 3), u, B // u))
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    head = [r"\begin{tabular}{@{}lllrrrrrrr@{}}", r"\toprule",
            r" & Option & Weights/acts & \makecell{GEMM\\class} & \makecell{$P$\\(TFLOP/s)} & "
            r"\makecell{$t_{\rm comp}$\\(ms)} & \makecell{$t_{\rm mem}$\\(ms)} & \makecell{cost /\\A8} & "
            r"\makecell{$\times4$ $\to$\\units $c$} & \makecell{$K$\\$=\lfloor 40/c\rfloor$} \\", r"\midrule"]
    body = "\n".join(head + lines + [r"\end{tabular}"])
    out = os.path.join(ROOT, "paper", "tables", "cost_math.tex")
    open(out, "w").write(body + "\n")
    for r in check:
        print(*r)
    print("->", out)


if __name__ == "__main__":
    main()
