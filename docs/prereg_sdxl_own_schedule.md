# Pre-registration: SDXL own-schedule test (Table 3, row "SDXL W8")

Written 2026-11-29, 18:28 CST, before any image of this experiment was generated. Committed together with the
schedules (`allocations/sdxl_chameleon_w8_ddim_elbo_dp_*_sig2_K{10,20}.json`), the job list
(`configs/sdxl_own_jobs.txt`) and the evaluation change (`scripts/chi_eval.py --family sdxl_elbo`).

## Question

Table 3 predicts, from the forward tables alone, that re-tuning the schedule for the quantized SDXL W8 model gains
almost nothing, but its "Observed" cell says "not run". Does the quantized model's own ELBO-DP schedule improve its
samples over the schedule chosen for the FP16 model, as it did on PixArt-alpha (KID -416/-351 at K=10)?

## Prediction (Theorem 4, `results/t17_table.json`, computed 2026-11-25)

Step-averaged sigmoid weighting, b = 2 (the weighting of the PixArt-alpha ELBO-DP test):

| option | CV^2(sqrt r_eff) | exact DP regret K=10 | exact DP regret K=20 |
|---|---|---|---|
| chameleon_a8 | 2.2e-3 | 1.008 | 1.007 |
| mxfp6 | 1.1e-4 | 1.000 (own path = FP path) | 1.002 |
| mxfp4 | 2.7e-2 | 1.091 | 1.074 |

Prediction: "no". Re-tuning the schedule gives no material gain on SDXL W8.

## Design (mirrors the PixArt-alpha ELBO-DP test, paper `sec:exp-a1`, `tab:a1`)

- Backbone: SDXL base 1.0, Chameleon W8 weights, DDIM, CFG 7.5, the defaults of `scripts/generate.py`.
- Schedules: `scripts/allocate.py --backbone sdxl --wbits 8 --method elbo_dp --elbo-weight sigmoid --elbo-b 2
  --nfe K --elbo-option {fp | O} --fixed-option O` on `tables/sdxl_chameleon_w8_forward.npz` (100-point grid).
  FP-chosen nodes: K=10 [0, 28, 40, 47, 52, 57, 61, 66, 73, 84, 100];
  K=20 [0, 19, 30, 36, 40, 44, 47, 50, 52, 54, 56, 58, 60, 62, 64, 67, 70, 75, 81, 89, 100].
  Own nodes: K=10 A8 [0, 23, 37, 45, 51, 56, 61, 66, 73, 84, 100], MXFP6 = FP path, MXFP4 [0, 17, 34, 44, 50,
  55, 60, 65, 72, 83, 100]; K=20 A8 [0, 16, 28, 35, 40, ...], MXFP6 [0, 18, 29, 35, 40, ...], MXFP4 [0, 12, 23,
  33, 39, ...] (full lists in the allocation files).
- Arms (17): for each cell (K, O), Qq = O on its own schedule and Qf = O on the FP-chosen schedule; Ff = FP16 on
  the FP-chosen schedule; Fq = FP16 on O's own schedule. Cells: K=10 with O in {A8, MXFP4}; K=20 with O in {A8,
  MXFP6, MXFP4}. K=10 MXFP6 is not generated: its own path equals the FP-chosen path, so its own-vs-FP contrast is
  0 by construction.
- Prompts: COCO-2014 evaluation pool, indices 6000-6499 (n = 500). No earlier experiment used them (earlier jobs
  stop at 5999). Seed = prompt index, so every arm shares the initial noise for a prompt (paired design).

## Metrics and contrasts

- Primary: KID x 10^3 against COCO-2014 val Inception features (clean-fid), as in Table 3 and the PixArt-alpha test.
  Also reported: FID, PickScore, CLIP score.
- Per cell, with 95% CIs from 500 paired prompt-bootstrap resamples (prompts resampled jointly across the cell's
  arms), via `scripts/chi_eval.py report --family sdxl_elbo`:
  sched_Q = m(Qq) - m(Qf) (the Table 3 "Observed" quantity), sched_FP = m(Fq) - m(Ff), and
  interaction = (m(Qq) - m(Fq)) - (m(Qf) - m(Ff)).

## Decision rule

- The prediction holds iff no cell shows a decisive own-schedule gain on KID, that is, a 95% CI of
  KID(Qq) - KID(Qf) lying entirely below 0.
- A decisive own-schedule loss (CI entirely above 0) is reported, and does not count as support for re-tuning.
- The outcome is reported whatever it is: Table 3 ("Observed", SDXL W8 row) and the appendix.

## Compute

NVIDIA A100 80GB and RTX A5000 GPUs, `scripts/chi_worker.sh` with `JOBS=configs/sdxl_own_jobs.txt`, 100-prompt shards.
