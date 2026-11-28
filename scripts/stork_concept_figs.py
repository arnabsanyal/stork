"""STORK concept figures (Figs. 1-6), redrawn from the author's draft SVGs in the paper style (scripts/stork_style.py).

Writes paper/figs/concept/<stem>.{pdf,svg}. The teaser, the noise strip in Fig. 4 and the sample grid use real
PixArt-alpha W4 samples from the B=40 arms; the lattice in Fig. 3 draws the actual joint-DP solution
(allocations/pixart_alpha_w4_jdp_joint_B40.json). Numbers quoted in the figures come from
results/stork_paper_numbers.json.
usage: python scripts/stork_concept_figs.py
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stork_style as S  # noqa: E402

S.apply()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "paper", "figs", "concept")
GEN = "data/gen"
os.makedirs(OUT, exist_ok=True)
W = 6.5   # \linewidth in inches
PX = {"fp": "pixart_alpha_w4_jdp_lin_fp_B40", "a8": "pixart_alpha_w4_bvs_chameleon_a8_B40",
      "mxfp6": "pixart_alpha_w4_jdp_lin_mxfp6_B40", "mxfp4": "pixart_alpha_w4_bvs_mxfp4_B40",
      "ref": "pixart_alpha_w4_jdp_lin_fp_B60"}
NUM = {(c["backbone"], c["wbits"], c["option"]): c
       for c in json.load(open(os.path.join(ROOT, "results", "stork_paper_numbers.json")))
       if c.get("src") == "main" and c.get("B", 40) == 40}


def img(arm, seed, size=256):
    return np.asarray(Image.open(f"{GEN}/{arm}/png/{seed}.png").convert("RGB").resize((size, size), Image.LANCZOS))


def save(fig, stem):
    for ext in ("pdf", "svg"):
        fig.savefig(os.path.join(OUT, f"{stem}.{ext}"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", stem)


def canvas(w, h):
    """Figure with one axes in data units = inches (1 unit = 1 in), no frame."""
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_axis_off()
    return fig, ax


def box(ax, x, y, w, h, fc, ec=S.INK, lw=0.6, r=0.025, z=2, **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                zorder=z, **kw))


def thumb(ax, im, x, y, s, ec=S.INK, lw=0.6):
    ax.imshow(im, extent=(x, x + s, y, y + s), zorder=3, interpolation="lanczos")
    ax.add_patch(Rectangle((x, y), s, s, fc="none", ec=ec, lw=lw, zorder=4))


def arrow(ax, p, q, c=S.INK2, lw=0.7, ms=6, z=1, **kw):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=c, lw=lw, zorder=z,
                                 shrinkA=0, shrinkB=0, **kw))


def noise_tile(seed, n=48):
    r = np.random.default_rng(seed).standard_normal((n, n, 3))
    r = 0.35 * r + 0.65 * r.mean(-1, keepdims=True)     # muted colour noise
    return np.clip(0.5 + 0.22 * r, 0, 1)


# ============================================================================ Fig. 1: one budget, three ways
def fig1():
    w, h = W, 2.15
    fig, ax = canvas(w, h)
    seed = 1012
    rows = [("fp", "FP16", 6, 6), ("8bit", "8-bit (A8)", 10, 4), ("mxfp4", "MXFP4", 13, 3)]
    keys = {"fp": None, "8bit": "chameleon_a8", "mxfp4": "mxfp4"}
    arms = {"fp": PX["fp"], "8bit": PX["a8"], "mxfp4": PX["mxfp4"]}
    x_lab, x_noise, x0, unit = 0.0, 0.95, 1.55, 0.073     # 40 units -> 2.92 in
    s = 0.52                                               # tile size
    x_end = x0 + 40 * unit
    x_img = x_end + 0.38
    x_ver = x_img + s + 0.12
    ys = [1.33, 0.72, 0.11]
    # budget bracket
    yb = 1.98
    ax.plot([x0, x0, x_end, x_end], [yb - 0.05, yb, yb, yb - 0.05], color=S.INK2, lw=0.7)
    ax.text((x0 + x_end) / 2, yb + 0.03, r"equal budget $B=40$ units per image", ha="center", va="bottom", fontsize=8)
    ax.plot([x_end, x_end], [0.05, yb - 0.05], color=S.MUTED, lw=0.6, ls=(0, (3, 2)), zorder=0)
    fp_kid = NUM[("pixart_alpha", 4, "chameleon_a8")]["KID"]["fp"]
    for (k, name, K, c), y in zip(rows, ys):
        col = S.PREC[k]
        ax.text(x_lab, y + s / 2 + 0.07, name, ha="left", va="center", fontsize=8.5, weight="bold")
        ax.text(x_lab, y + s / 2 - 0.1, rf"$K={K}$ steps $\times$ {c} units", ha="left", va="center",
                fontsize=7, color=S.INK2)
        ax.imshow(noise_tile(7), extent=(x_noise, x_noise + s, y, y + s), zorder=3, interpolation="nearest")
        ax.add_patch(Rectangle((x_noise, y), s, s, fc="none", ec=S.INK, lw=0.6, zorder=4))
        ym = y + s / 2
        ax.plot([x_noise + s, x0], [ym, ym], color=S.MUTED, lw=0.6, zorder=1)
        bh = 0.13 + 0.035 * c       # block height grows with per-step cost
        gap = 0.022
        for i in range(K):
            bx = x0 + i * c * unit
            box(ax, bx + gap / 2, ym - bh / 2, c * unit - gap, bh, col, ec=S.INK if k != "fp" else col, lw=0.5,
                r=0.018)
        arrow(ax, (x0 + K * c * unit + 0.02, ym), (x_img - 0.03, ym), c=S.INK2)
        thumb(ax, img(arms[k], seed), x_img, y, s)
        if keys[k]:
            cse = NUM[("pixart_alpha", 4, keys[k])]
            kid, d = cse["KID"]["o"], cse["dKID"]["v"]
            good = d < 0
            ax.text(x_ver, ym + 0.08, "✓" if good else "✗", fontsize=11, ha="left", va="center",
                    color=S.THEME if good else S.INK2, fontfamily="DejaVu Sans")
            ax.text(x_ver + 0.17, ym + 0.08, f"KID {kid:.1f}", fontsize=7.5, ha="left", va="center")
            ax.text(x_ver + 0.17, ym - 0.08, r"$\Delta=$" + f"{d:+.1f}".replace("-", "\u2212"), fontsize=7, ha="left", va="center",
                    color=S.INK2)
        else:
            ax.text(x_ver + 0.17, ym + 0.08, f"KID {fp_kid:.1f}", fontsize=7.5, ha="left", va="center")
            ax.text(x_ver + 0.17, ym - 0.08, "baseline", fontsize=7, ha="left", va="center", color=S.INK2)
    ax.text(x_noise + s / 2, yb + 0.03, r"$x_T$", ha="center", va="bottom", fontsize=8)
    ax.text(x_img + s / 2, yb + 0.03, r"$x_0$ (same seed)", ha="center", va="bottom", fontsize=8)
    ax.text(x_ver + 0.17, yb + 0.03, r"KID$\times10^3$", ha="left", va="bottom", fontsize=8)
    save(fig, "fig1_teaser")


# ============================================================================ Fig. 2: second vs first order
def fig2():
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.2), sharey=True, gridspec_kw=dict(wspace=0.12))
    ylo, yhi = 0, 3.2
    # (a) schedules
    ax = axs[0]
    t_fp = np.linspace(0.04, 0.96, 10) ** 1.15
    t_q = t_fp + 0.012 * np.sin(np.arange(10) * 1.7)
    for row, (tt, c, lab) in enumerate(((t_fp, S.PREC["fp"], "FP16-optimal schedule"),
                                         (t_q, S.THEME, "re-tuned for\nthe quantized model"))):
        y0 = 3.0 - 0.28 * row
        tt = 0.04 + 0.6 * tt
        ax.vlines(tt, y0 - 0.09, y0 + 0.09, color=c, lw=1.8, capstyle="round")
        ax.text(0.69, y0, lab, ha="left", va="center", fontsize=6.5, color=c)
    eps = np.linspace(-1, 1, 200)
    base = 0.9
    ax.plot((eps + 1) / 2, base + 0.25 * eps ** 2, color=S.INK, lw=1.1)
    e1 = 0.12
    ax.plot([0.5], [base], "o", ms=4.5, color=S.PREC["fp"], mec="white", mew=0.6, zorder=5)
    ax.plot([0.5 + e1 / 2], [base + 0.25 * e1 ** 2], "o", ms=4.5, color=S.THEME, mec="white", mew=0.6, zorder=5)
    ax.annotate(r"regret $=1+\frac{1}{4}\varepsilon^2$" + "\n(second order)", (0.56, base + 0.02), (0.66, 1.65),
                fontsize=7.5, ha="left", va="center", arrowprops=dict(arrowstyle="-", color=S.INK2, lw=0.6))
    ax.set_title("(a) Re-tuning the timesteps", loc="left")
    ax.set_xticks([])
    ax.set_xlabel(r"schedule perturbation $\varepsilon$ (relative step density)")
    ax.text(0.03, 2.45, "clean", fontsize=6.5, color=S.INK2, ha="left", va="top")
    ax.text(0.67, 2.45, "noise", fontsize=6.5, color=S.INK2, ha="right", va="top")
    ax.annotate("", (0.67, 2.55), (0.03, 2.55), arrowprops=dict(arrowstyle="-|>", color=S.MUTED, lw=0.5,
                                                              mutation_scale=5))
    # (b) precision
    ax = axs[1]
    opts = [("fp", "FP16"), ("8bit", "8-bit"), ("mxfp6", "MXFP6"), ("mxfp4", "MXFP4")]
    lev = {"fp": 0.9, "8bit": 0.6, "mxfp6": 1.3, "mxfp4": 2.05}   # schematic, ordered as in Table (PixArt W4 KID)
    tick = np.linspace(0.04, 0.96, 12)
    for i, tt in enumerate(tick):
        ax.vlines(tt, 2.91, 3.09, color=S.PREC[opts[i // 3][0]], lw=1.8, capstyle="round")
    ax.annotate("", (0.97, 2.7), (0.03, 2.7), arrowprops=dict(arrowstyle="-|>", color=S.MUTED, lw=0.5,
                                                                mutation_scale=5))
    ax.text(0.03, 2.6, "clean", fontsize=6.5, color=S.INK2, ha="left", va="top")
    ax.text(0.97, 2.6, "noise", fontsize=6.5, color=S.INK2, ha="right", va="top")
    xs = np.linspace(0, 1, 5)
    for i, (k, lab) in enumerate(opts):
        ax.plot([xs[i], xs[i + 1]], [lev[k]] * 2, color=S.PREC[k], lw=2.2, solid_capstyle="butt")
        if i:
            ax.plot([xs[i]] * 2, [lev[opts[i - 1][0]], lev[k]], color=S.INK, lw=0.6)
        ax.text((xs[i] + xs[i + 1]) / 2, lev[k] + 0.1, lab, ha="center", va="bottom", fontsize=7)
    ax.annotate("", (0.47, 2.05), (0.47, 0.6), arrowprops=dict(arrowstyle="<|-|>", color=S.INK2, lw=0.6,
                                                             mutation_scale=6))
    ax.text(0.45, 1.65, r"$\propto c_o\,r_o$" + "\n(first order)", ha="right", va="center", fontsize=7.5)
    ax.set_title("(b) Changing the activation precision", loc="left")
    ax.set_xticks([])
    ax.set_xlabel("option $o$ at equal cost")
    for ax in axs:
        ax.set_ylim(ylo, yhi)
        ax.set_xlim(-0.02, 1.02)
        ax.grid(False)
        ax.set_yticks([])
        ax.spines["left"].set_visible(ax is axs[0])
    axs[0].set_ylabel("sampling error at fixed $B$\n(schematic)")
    save(fig, "fig2_first_vs_second_order")


# ============================================================================ Fig. 3: joint DP lattice
def fig3():
    A = json.load(open(os.path.join(ROOT, "allocations", "pixart_alpha_w4_jdp_joint_B40.json")))
    L = json.load(open(os.path.join(ROOT, "allocations", "pixart_alpha_w4_bvs_chameleon_a8_B40.json")))
    cost = {"fp": 6, "chameleon_a8": 4, "mxfp6": 4, "mxfp4": 3}
    grid = set()
    for f in os.listdir(os.path.join(ROOT, "allocations")):
        if f.startswith("pixart_alpha_w4_jdp_") and f.endswith(".json"):
            grid |= {round(t) for t in json.load(open(os.path.join(ROOT, "allocations", f)))["schedule_t"]}
    grid = np.array(sorted(grid, reverse=True), float)
    fig, ax = plt.subplots(figsize=(W * 0.86, 2.5))
    tx = lambda t: 999 - t                      # noise at left
    gx = tx(grid)
    rows = np.arange(0, 42 + 1, 2)
    X, Y = np.meshgrid(gx, rows)
    ax.plot(X.ravel(), Y.ravel(), ".", ms=1.3, color="#CFCFCF", zorder=1)
    rng = np.random.default_rng(3)
    for _ in range(140):   # faint alternative edges
        i = rng.integers(0, len(gx) - 1)
        j = min(len(gx) - 1, i + rng.integers(1, 5))
        y0 = rng.choice(rows[:-3])
        dy = rng.choice([4, 6])
        if y0 + dy <= 42:
            ax.plot([gx[i], gx[j]], [y0, y0 + dy], color="#E4E4E4", lw=0.4, zorder=0)

    def path(alloc, **kw):
        t = np.array(alloc["schedule_t"])
        c = np.concatenate([[0], np.cumsum([cost[o] for o in alloc["options_per_step"]])])
        return tx(t), c, alloc["options_per_step"]

    x, c, ops = path(L)
    ax.plot(x, c, color=S.THEME, lw=0.9, ls=(0, (3, 2)), zorder=2)
    ax.plot(x, c, "o", ms=2.6, mfc="white", mec=S.THEME, mew=0.7, zorder=3)
    ax.text(x[6] + 15, c[6] - 1.2, r"all 8-bit, $K=10$ (linear-$t$)", fontsize=7, color=S.THEME, ha="left",
            va="top")
    x, c, ops = path(A)
    for i, o in enumerate(ops):
        col = S.OPTCOL[o]
        ax.annotate("", (x[i + 1], c[i + 1]), (x[i], c[i]), zorder=4,
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.8 if o == "fp" else 2.2, mutation_scale=7,
                                    shrinkA=2.5, shrinkB=2.5))
    ax.plot(x, c, "o", ms=4, mfc="white", mec=S.INK, mew=0.9, zorder=5)
    ax.text(x[3] - 20, c[3] + 1.5, "joint DP: 6 FP16 steps", fontsize=7.5, ha="right", va="bottom")
    ax.annotate("then 1 MXFP6 step", (0.5 * (x[6] + x[7]), 0.5 * (c[6] + c[7])), (x[6] + 30, 31), fontsize=7.5,
                ha="left", va="center", arrowprops=dict(arrowstyle="-", color=S.INK2, lw=0.5, shrinkB=2))
    ax.axhline(40, color=S.INK2, lw=0.7, ls=(0, (4, 2)), zorder=1)
    ax.text(0, 40.6, r"budget $B=40$", fontsize=7.5, va="bottom", ha="left", color=S.INK,
            bbox=dict(fc="white", ec="none", pad=0.3))
    i = 0
    ax.annotate("", (x[0] - 14, c[1]), (x[0] - 14, c[0]),
                arrowprops=dict(arrowstyle="<->", color=S.INK2, lw=0.5, mutation_scale=5, shrinkA=0, shrinkB=0))
    ax.text(x[0] - 20, c[1] / 2, r"$c_{\rm FP}$", fontsize=7, ha="right", va="center")
    ax.set_xlim(-30, 1000)
    ax.set_ylim(-2, 44)
    ax.set_xticks([0, 999], ["$t=T$ (noise)", "$t=0$ (clean)"])
    ax.set_yticks([0, 20, 40])
    ax.set_ylabel(r"budget spent $\sum c_o$")
    ax.set_xlabel("timestep node (DP state = node, budget spent)")
    ax.grid(False)
    h = [plt.Line2D([], [], color=S.OPTCOL[o], lw=2, label=n) for o, n in
         (("fp", r"FP16 ($c=6$)"), ("chameleon_a8", r"8-bit ($c=4$)"), ("mxfp6", r"MXFP6 ($c=4$)"))]
    lg = ax.legend(handles=h, loc="lower right", ncol=1, fontsize=7, handlelength=1.6, frameon=True,
                   framealpha=1, edgecolor="white", borderpad=0.4)
    lg.get_frame().set_linewidth(0)
    save(fig, "fig3_joint_dp_lattice")


# ============================================================================ Fig. 4: why predictors fail
def fig4():
    fig = plt.figure(figsize=(W, 2.75))
    gs = fig.add_gridspec(4, 2, width_ratios=[1, 0.19], height_ratios=[1, 1, 1, 0.62], hspace=0.12, wspace=0.04,
                          left=0.17, right=0.995, top=0.97, bottom=0.11)
    t = np.linspace(0, 1, 400)
    band = (0.86, 1.0)
    ax1, ax2, ax3 = (fig.add_subplot(gs[i, 0]) for i in range(3))
    # A8 and MXFP6 have the same cost and the same error spike (13.8x at t_max on PixArt-alpha W4, Fig. error_ratio)
    r8 = 1 + 0.01 * np.sin(6 * t) + 2.4 * np.exp((t - 1) / 0.04)
    r6 = 1.03 + 0.01 * np.sin(5 * t + 1) + 2.35 * np.exp((t - 1) / 0.041)
    ax1.plot(t, r8, color=S.THEME, lw=1.6, label="8-bit (A8)")
    ax1.plot(t, r6, color=S.PREC["mxfp6"], lw=1.6, ls=(0, (4, 1.5)), label="MXFP6")
    ax1.axhline(1, color=S.MUTED, lw=0.5, ls=(0, (2, 2)))
    ax1.legend(loc="upper left", ncol=2, fontsize=6.5, handlelength=1.4, borderaxespad=0.1)
    ax2.plot(t, np.exp(-((t - 0.45) / 0.19) ** 2), color=S.INK, lw=1.3)
    ax3.plot(t, 0.15 + np.exp(-((t - 0.27) / 0.13) ** 2), color=S.MUTED, lw=1.3)
    labs = [("error ratio", r"$r_o(t)=D_\epsilon^o/D_\epsilon^{\rm FP}$"), ("ELBO weight", r"$w(t)$"),
            ("image-quality", "sensitivity (KID)")]
    for ax, (a, b) in zip((ax1, ax2, ax3), labs):
        ax.axvspan(*band, color=S.THEME_TINT, lw=0, zorder=0)
        ax.set_xlim(0, 1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color(S.RULE)
        ax.text(-0.02, 0.55, a, transform=ax.transAxes, ha="right", va="bottom", fontsize=8)
        ax.text(-0.02, 0.5, b, transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=S.INK2)
    ax1.set_ylim(0.7, 3.8)
    ax1.text(0.84, 0.88, "same cost, same error spike", transform=ax1.transAxes, ha="right", va="center",
             fontsize=7, color=S.THEME)
    ax2.text(0.84, 0.75, r"... where $w(t)\approx 0$", transform=ax2.transAxes, ha="right", va="center",
             fontsize=7, color=S.THEME)
    # strip of noised x_t
    ax4 = fig.add_subplot(gs[3, 0])
    ax4.set_axis_off()
    x0 = img(PX["ref"], 1012, 160).astype(float) / 255
    betas = np.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000) ** 2
    ab = np.cumprod(1 - betas)
    rng = np.random.default_rng(0)
    eps = rng.standard_normal(x0.shape)
    n = 12
    ax4.set_xlim(0, 1)
    ax4.set_ylim(0, 1)
    wd = 1 / n
    for i in range(n):
        tt = int(round(i / (n - 1) * 999))
        xt = np.sqrt(ab[tt]) * (2 * x0 - 1) + np.sqrt(1 - ab[tt]) * eps
        xt = np.clip((xt + 1) / 2, 0, 1)
        ax4.imshow(xt, extent=(i * wd + 0.004, (i + 1) * wd - 0.004, 0.02, 0.98), aspect="auto", zorder=2)
    arrow(ax4, (0, -0.12), (1, -0.12), c=S.INK2, clip_on=False)
    ax4.text(0, -0.2, "clean", ha="left", va="top", fontsize=7.5, transform=ax4.transData)
    ax4.text(1, -0.2, "pure noise", ha="right", va="top", fontsize=7.5)
    ax4.text(0.5, -0.2, r"noise level $t$", ha="center", va="top", fontsize=7.5)
    ax4.text(-0.02, 0.5, r"$x_t$", transform=ax4.transAxes, ha="right", va="center", fontsize=8)
    # outputs
    axo = fig.add_subplot(gs[0:3, 1])
    axo.set_axis_off()
    axo.set_xlim(0, 1)
    axo.set_ylim(0, 3)
    axo.text(0.5, 3.0, "outputs", ha="center", va="bottom", fontsize=7.5, color=S.INK2)
    for j, (k, arm, opt) in enumerate((("8bit", PX["a8"], "chameleon_a8"), ("mxfp6", PX["mxfp6"], "mxfp6"))):
        y = 1.75 - j * 1.55
        axo.imshow(img(arm, 1012, 160), extent=(0.08, 0.92, y, y + 1.0), zorder=2)
        axo.add_patch(Rectangle((0.08, y), 0.84, 1.0, fc="none", ec=S.PREC[k], lw=1.2, zorder=3))
        d = NUM[("pixart_alpha", 4, opt)]["dKID"]["v"]
        axo.text(0.5, y - 0.04, ("8-bit", "MXFP6")[j] + rf": $\Delta$KID ${d:+.0f}$", ha="center", va="top",
                 fontsize=6.5)
    save(fig, "fig4_predictors_fail")


# ============================================================================ Fig. 5: static vs per-timestep
def fig5():
    w, h = W, 2.0
    fig, ax = canvas(w, h)
    widths = [0.035, 0.06, 0.09, 0.13, 0.175]   # activation spread per timestep (clean -> noise)
    pw = 2.85                                    # panel width
    nb = 13
    for p, x_off in enumerate((0.15, 3.45)):
        ax.text(x_off + pw / 2, h - 0.05, ("(a) One range for all steps (static)",
                                           "(b) Per-timestep ranges (Chameleon A8)")[p],
                ha="center", va="top", fontsize=8.5)
        slot = pw / 5
        base = 1.05
        lo_all, hi_all = x_off + 0.03, x_off + pw - 0.03
        for i, sd in enumerate(widths):
            cx = x_off + slot * (i + 0.5)
            ax.plot([cx - slot / 2 + 0.05, cx + slot / 2 - 0.05], [base, base], color=S.MUTED, lw=0.6)
            e = np.linspace(-1, 1, nb + 1) * sd * 1.3
            hv = np.exp(-0.5 * (0.5 * (e[1:] + e[:-1]) / (sd / 2.2)) ** 2)
            hv = hv / hv.max() * (0.62 - 1.3 * sd)
            for k in range(nb):
                if hv[k] > 0.012:
                    ax.add_patch(Rectangle((cx + e[k], base), (e[1] - e[0]) * 0.86, hv[k], fc=S.FILL, ec=S.INK2,
                                           lw=0.4, zorder=2))
            lo, hi = cx - sd * 1.3, cx + sd * 1.3
            if p == 1:
                yb = base - 0.12
                ax.plot([lo, lo, hi, hi], [yb + 0.06, yb, yb, yb + 0.06], color=S.THEME, lw=1.1)
                for q in np.linspace(lo, hi, 9)[1:-1]:
                    ax.plot([q, q], [yb, yb + 0.03], color=S.THEME, lw=0.5)
                arrow(ax, (cx, 0.56), (cx, yb - 0.02), c=S.THEME, lw=0.6, ms=5)
        if p == 0:
            yb = base - 0.12
            ax.plot([lo_all, lo_all, hi_all, hi_all], [yb + 0.06, yb, yb, yb + 0.06], color=S.INK, lw=1.1)
            for q in np.linspace(lo_all, hi_all, 9)[1:-1]:
                ax.plot([q, q], [yb, yb + 0.03], color=S.INK, lw=0.5)
            ax.text((lo_all + hi_all) / 2, yb - 0.08, r"one range $[\alpha,\beta]$ and one scale for every $t$",
                    ha="center", va="top", fontsize=7.5)
            ax.text(x_off + slot * 0.5, yb - 0.32, "narrow steps fall in\n1\u20132 quantization bins", ha="center", va="top",
                    fontsize=6.5, color=S.INK2)
        else:
            ax.plot([x_off + slot * 0.5, x_off + slot * 4.5], [0.56, 0.56], color=S.THEME, lw=0.6)
            lx = x_off + pw / 2
            box(ax, lx - 0.36, 0.27, 0.72, 0.2, "white", ec=S.THEME, lw=0.8)
            ax.text(lx, 0.37, r"LUT $t\mapsto[\alpha_t,\beta_t]$", ha="center", va="center", fontsize=7)
            ax.plot([lx, lx], [0.47, 0.56], color=S.THEME, lw=0.6)
        arrow(ax, (x_off, 0.06), (x_off + pw, 0.06), c=S.INK2)
        ax.text(x_off, 0.1, "clean", fontsize=7, ha="left", va="bottom", color=S.INK2)
        ax.text(x_off + pw, 0.1, "noise", fontsize=7, ha="right", va="bottom", color=S.INK2)
        ax.text(x_off + pw / 2, 0.1, "timestep", fontsize=7, ha="center", va="bottom", color=S.INK2)
    ax.plot([3.3, 3.3], [0.1, h - 0.1], color=S.RULE, lw=0.6)
    save(fig, "fig5_static_vs_pertimestep")


# ============================================================================ Fig. 6: equal-cost sample grid
def fig6():
    seeds = [1001, 1005, 1000, 1014]
    sys.path.insert(0, ROOT)
    from bos.eval.prompts import _all_captions
    allc = _all_captions()
    cols = [("fp", "FP16", r"$K=6$", PX["fp"]), ("8bit", "8-bit (A8)", r"$K=10$", PX["a8"]),
            ("mxfp6", "MXFP6", r"$K=10$", PX["mxfp6"]), ("mxfp4", "MXFP4", r"$K=13$", PX["mxfp4"]),
            (None, "FP16 reference", r"$K=10$, 60 units", PX["ref"])]
    s, g, gap_ref = 1.0, 0.06, 0.22
    xl = 1.15
    w = xl + 5 * s + 4 * g + gap_ref
    hgt = 0.62 + 4 * s + 3 * g
    fig, ax = canvas(w, hgt)
    y_top = 4 * s + 3 * g
    for j, (k, name, sub, arm) in enumerate(cols):
        x = xl + j * (s + g) + (gap_ref if k is None else 0)
        chip = S.PREC[k] if k else "white"
        tc = "white" if k in ("fp", "8bit", "mxfp6") else S.INK
        box(ax, x + 0.06, y_top + 0.07, s - 0.12, 0.17, chip, ec=chip if k else S.INK2, lw=0.6, r=0.04)
        ax.text(x + s / 2, y_top + 0.155, name, ha="center", va="center", fontsize=7.5, color=tc, weight="bold")
        ax.text(x + s / 2, y_top + 0.31, sub, ha="center", va="bottom", fontsize=7, color=S.INK2)
        for i, sd in enumerate(seeds):
            y = y_top - (i + 1) * s - i * g
            thumb(ax, img(arm, sd, 320), x, y, s, ec=S.INK, lw=0.4)
    yb = y_top + 0.52
    x1, x2 = xl, xl + 4 * s + 3 * g
    ax.plot([x1, x1, x2, x2], [yb - 0.04, yb, yb, yb - 0.04], color=S.INK2, lw=0.6)
    ax.text((x1 + x2) / 2, yb + 0.02, r"equal cost, $B=40$ units", ha="center", va="bottom", fontsize=7.5,
            bbox=dict(fc="white", ec="none", pad=0.6))
    import textwrap
    for i, sd in enumerate(seeds):
        y = y_top - (i + 0.5) * s - i * g
        ax.text(xl - 0.08, y, "\n".join(textwrap.wrap(allc[sd].strip().rstrip("."), 24)), ha="right",
                va="center", fontsize=6.5, style="italic", color=S.INK2)
    save(fig, "fig6_samples")


def fig7():
    """Style strip for the KID confound (Section 7.3): one prompt, FP16 at 6 and 10 steps, W4 weights with FP16
    activations, and W4A8, all at K=10 except the reference."""
    seed = 1001
    cols = [("fp", "FP16", r"$K=6$, 36 units", PX["fp"]),
            (None, "FP16", r"$K=10$, 60 units", "pixart_alpha_w4_diag_fp_K10"),
            (None, "W4A16", r"$K=10$", "pixart_alpha_w4_diag_a16_K10"),
            ("8bit", "W4A8 (A8)", r"$K=10$, 40 units", PX["a8"])]
    s, g = 0.95, 0.07
    w = 4 * s + 3 * g
    hgt = s + 0.46
    fig, ax = canvas(w, hgt)
    for j, (k, name, sub, arm) in enumerate(cols):
        x = j * (s + g)
        chip = S.PREC[k] if k else "white"
        tc = "white" if k else S.INK
        box(ax, x + 0.05, s + 0.07, s - 0.10, 0.16, chip, ec=chip if k else S.INK2, lw=0.6, r=0.04)
        ax.text(x + s / 2, s + 0.15, name, ha="center", va="center", fontsize=7, color=tc, weight="bold")
        ax.text(x + s / 2, s + 0.28, sub, ha="center", va="bottom", fontsize=6.5, color=S.INK2)
        thumb(ax, img(arm, seed, 320), x, 0, s, ec=S.INK, lw=0.4)
    save(fig, "fig7_style_strip")


if __name__ == "__main__":
    which = sys.argv[1:] or ["1", "2", "3", "4", "5", "6", "7"]
    for k in which:
        globals()[f"fig{k}"]()
