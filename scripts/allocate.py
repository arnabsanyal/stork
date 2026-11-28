"""Allocation: schedule + per-bucket options from measured tables, under one budget.

Methods
  ours          joint options x schedule (alternation of exhaustive option search and MM-DP), budget U
  ours_sched    schedule only, options fixed (--fixed-option), fixed NFE (M3) or budget
  fp_dp         DP on truncation only (D = 0), fixed NFE
  uniform       all buckets one option (--fixed-option), schedule by DP at equal budget
  cheap_early   cheap option in high-noise buckets, A8 elsewhere; schedule by DP at equal budget
  default       the sampler's default schedule (scored on the grid), all chameleon_a8
  elbo_dp       Watson ELBO-DP at fixed NFE (T1): edge cost 1/2 (SNR_s - SNR_t) M_e(t), with M_e from the
                forward-marginal table of --elbo-option (fp = Watson ELBO-DP; = --fixed-option gives the
                chi-schedule, i.e. the quantized ELBO-DP); sampled with --fixed-option in every bucket
Ablation flags (A1/A3/A4): --no-coherent --no-phi --no-trunc --rho-const --allowed --one-shot
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bos.baselines import cheap_early, default_schedule, snap_to_grid  # noqa: E402
from bos.cost import LayerStat, ModelStat, option_costs  # noqa: E402
from bos.dp import alternate, dp_additive, mm_dp  # noqa: E402
from bos.dp.build import build_problem, load_table, schedule_for, solver_coord  # noqa: E402
from bos.utils import JsonlLogger, config_hash  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--backbone", required=True)
ap.add_argument("--wbits", type=int, required=True)
ap.add_argument("--quantizer", default="chameleon")
ap.add_argument("--table", default=None)
ap.add_argument("--solver", default="ddim")
ap.add_argument("--method", default="ours")
ap.add_argument("--budget", type=float, default=None, help="A8 guided-eval units (CFG pair = 1 unit)")
ap.add_argument("--nfe", type=int, default=None, help="fixed number of steps (M3)")
ap.add_argument("--options", default="chameleon_a8,mxfp6,mxfp4")
ap.add_argument("--fixed-option", default="chameleon_a8")
ap.add_argument("--elbo-option", default=None, help="elbo_dp: option whose M(t) defines the edge costs (fp or an option)")
ap.add_argument("--elbo-weight", default="one", choices=["one", "sigmoid"],
                help="elbo_dp: Kingma-Gao weighting w(lambda); one = Watson ELBO-DP, sigmoid = sigmoid(b - log SNR)")
ap.add_argument("--elbo-b", type=float, default=0.0, help="elbo_dp: sigmoid bias b (log-SNR convention)")
ap.add_argument("--forward-table", default=None, help="elbo_dp: forward-marginal table (default tables/<tag>_forward.npz)")
ap.add_argument("--allowed", default=None, help="comma list of options the search may use (A3)")
ap.add_argument("--device", default="b200")
ap.add_argument("--operand-rule", default="max", choices=["max", "act"])
ap.add_argument("--resolution", type=int, default=10)
ap.add_argument("--phi-at", default="end", choices=["end", "start"])
ap.add_argument("--rho-bar-mode", default="max", choices=["max", "mean", "zero"])
ap.add_argument("--no-coherent", action="store_true")
ap.add_argument("--no-phi", action="store_true")
ap.add_argument("--no-trunc", action="store_true")
ap.add_argument("--rho-const", type=float, default=None)
ap.add_argument("--one-shot", action="store_true", help="A4: one DP on the incoherent sum only")
ap.add_argument("--experiment", default="M4")
ap.add_argument("--out", default=None)
args = ap.parse_args()

t0 = time.time()
tag = f"{args.backbone}_{args.quantizer}_w{args.wbits}"
T = load_table(args.table or os.path.join(ROOT, "tables", f"{tag}.npz"))
options = args.options.split(",")
ms = json.load(open(os.path.join(ROOT, "tables", f"{args.backbone}_modelstat.json")))
stat = ModelStat([LayerStat(**{k: l[k] for k in ("name", "macs", "act_in", "params", "quantized")})
                  for l in ms["layers"]], other_flops=ms["other_flops"])  # attention BMMs + unquantized layers
oc = option_costs(stat, options, args.wbits, args.device, operand_rule=args.operand_rule, resolution=args.resolution)
cost_int = [oc[o]["int"] for o in options]

prob = build_problem(T, args.backbone, args.solver, options, cost_int, phi_at=args.phi_at,
                     rho_bar_mode="zero" if args.no_coherent else args.rho_bar_mode,
                     zero_quant=args.method == "fp_dp", use_phi=not args.no_phi, use_trunc=not args.no_trunc,
                     rho_override=args.rho_const)
sched = schedule_for(args.backbone)
coord = solver_coord(sched, args.solver, prob.t)
B = prob.num_buckets
U = None if args.budget is None else int(round(args.budget * args.resolution))
fixed = options.index(args.fixed_option)
hist, alt_hist = [], []

if args.method == "ours":
    allowed = None if args.allowed is None else [options.index(o) for o in args.allowed.split(",")]
    opts0 = tuple([options.index("chameleon_a8")] * B)
    path, opts, alt_hist = alternate(prob, U, opts0=opts0, coord=coord, allowed=allowed)
elif args.method in ("ours_sched", "fp_dp", "uniform", "cheap_early"):
    opts = tuple([fixed] * B) if args.method != "cheap_early" else cheap_early(options)
    if args.nfe is not None:
        r, UU, exact = np.ones(prob.G, int), args.nfe, True
    else:
        r, UU, exact = prob.resources(opts), U, False
    if args.one_shot:
        inc, _ = prob.edge_tables(opts)
        path, _ = dp_additive(inc, r, UU, exact)
    else:
        # MM-DP with the requested resource vector
        save = prob.cost.copy()
        if args.nfe is not None:
            prob.cost = np.ones_like(prob.cost); prob.evals_per_step = 1
        path, hist = mm_dp(prob, opts, UU, exact, coord)
        prob.cost = save
elif args.method == "elbo_dp":
    from bos.dp import watson_edges  # noqa: E402
    assert args.nfe is not None, "elbo_dp runs at a fixed NFE (--nfe)"
    F = load_table(args.forward_table or os.path.join(ROOT, "tables", f"{tag}_forward.npz"))
    assert np.allclose(np.asarray(F["grid_t"], float), prob.t[:-1]), "forward table grid != main table grid"
    snr = sched.snr(prob.t)
    eo = args.elbo_option or args.fixed_option
    Mfull = {o: np.append(np.asarray(F[f"M/{o}"], float), 0.0) for o in ["fp"] + options if f"M/{o}" in F}
    if args.elbo_weight == "one":
        W = watson_edges(snr, Mfull[eo])
    else:  # exact strided weighted ELBO on the forward-marginal eps error (T1 eps-form)
        from bos.dp import weighted_elbo_edges  # noqa: E402
        W = weighted_elbo_edges(sched.logsnr(prob.t), np.asarray(F[f"Deps/{eo}"], float), "sigmoid", b=args.elbo_b)
    path, _ = dp_additive(W, np.ones(prob.G, int), args.nfe, exact=True)
    opts = tuple([fixed] * B)
    elbo_terms = {o: float(sum(watson_edges(snr, M)[i, j] for i, j in zip(path[:-1], path[1:])))
                  for o, M in Mfull.items()}
elif args.method == "default":
    opts = tuple([options.index("chameleon_a8")] * B)
    ts_def = default_schedule(args.backbone, args.nfe)
    path = snap_to_grid(ts_def, prob.t)
else:
    raise ValueError(args.method)

terms = prob.J(path, opts, terms=True)
if args.method == "elbo_dp":
    terms["elbo_edge_cost"] = elbo_terms  # schedule-dependent ELBO edge sum under each option's M (T1)
    terms["elbo_option"] = eo
    terms["elbo_weight"] = args.elbo_weight if args.elbo_weight == "one" else f"sigmoid_b{args.elbo_b:g}"
# score with the full objective too (ablations optimize a reduced one)
full = build_problem(T, args.backbone, args.solver, options, cost_int, phi_at=args.phi_at,
                     rho_bar_mode=args.rho_bar_mode)
terms["J_full"] = full.J(path, opts)
res = dict(backbone=args.backbone, wbits=args.wbits, solver=args.solver, method=args.method,
           budget=args.budget, nfe_target=args.nfe, nodes=list(map(int, path)),
           schedule_t=[float(prob.t[i]) for i in path] if args.method != "default" else
           [float(x) for x in default_schedule(args.backbone, args.nfe)],
           options_per_bucket=[options[o] for o in opts], option_cost_rel={o: oc[o]["rel"] for o in options},
           option_cost_int=dict(zip(options, cost_int)), device=args.device, operand_rule=args.operand_rule,
           terms=terms, mm_history=hist, alt_history=alt_hist, seconds=time.time() - t0,
           flags=dict(no_coherent=args.no_coherent, no_phi=args.no_phi, no_trunc=args.no_trunc,
                      rho_const=args.rho_const, one_shot=args.one_shot, allowed=args.allowed, phi_at=args.phi_at))
name = args.out or f"{tag}_{args.solver}_{args.method}" + (f"_{args.fixed_option}" if args.method in ("ours_sched", "uniform") else "") \
    + (f"_m{eo}_{args.fixed_option}" if args.method == "elbo_dp" else "") \
    + (f"_sig{args.elbo_b:g}" if args.method == "elbo_dp" and args.elbo_weight == "sigmoid" else "") \
    + (f"_B{args.budget:g}" if args.budget is not None else "") + (f"_K{args.nfe}" if args.nfe else "")
os.makedirs(os.path.join(ROOT, "allocations"), exist_ok=True)
json.dump(res, open(os.path.join(ROOT, "allocations", name + ".json"), "w"), indent=1)
JsonlLogger(os.path.join(ROOT, "results", "allocate.jsonl"),
            dict(config_hash=config_hash(vars(args)), seed=None, backbone=args.backbone, experiment_id=args.experiment,
                 quantizer=args.quantizer, wbits=args.wbits, budget=args.budget, solver=args.solver)).log(**res)
print(json.dumps({k: res[k] for k in ("method", "nodes", "options_per_bucket", "terms", "seconds")}, indent=None))
