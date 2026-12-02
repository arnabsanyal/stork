# Post-hoc check for the SDXL own-schedule test (not pre-registered)

Decided 2026-11-29, 19:46 CST, after the pre-registered analysis (`docs/prereg_sdxl_own_schedule.md`,
`results/chi_report_sdxl_elbo.json`) had been run and read. Committed before any image of this check was generated.

## Primary result that prompted it

The pre-registered prediction failed: every generated cell shows a decisive own-schedule KID gain
(own - FP-chosen, KID x 10^3: K=10 A8 -66.0 [-74.9, -56.5], MXFP4 -257.9 [-267.5, -247.3]; K=20 A8 -21.7
[-26.5, -17.3], MXFP6 -0.80 [-1.39, -0.30], MXFP4 -38.3 [-44.5, -33.2]). FP16 itself scores KID 34.4 at K=10 on
the FP-chosen ELBO schedule (first step 999 -> 627), which suggests that both ELBO schedules are poor for samples.

## Question

Does the quantized model's own ELBO-DP schedule beat the hand-designed linear-t schedule that the paper uses
everywhere else, on the same prompts? (The paper's claim: tuned schedules give no gain over a fixed hand-designed
schedule. On PixArt-alpha the own ELBO schedules lost to the uniform log-SNR grid.)

## Design

- Linear-t, t_k = 999 (1 - k/K), DDIM, SDXL W8, CFG 7.5, K in {10, 20}; arms: A8, MXFP6, MXFP4 (Lq) and FP16 (Lf).
  Allocation files `allocations/sdxl_w8_ddim_lin_{O}_K{K}.json`; jobs `configs/sdxl_own_posthoc_jobs.txt`.
- Same prompts (COCO eval pool 6000-6499) and seeds as the pre-registered arms, so every contrast is paired.
- Contrasts (KID primary, PickScore and FID reported), 95% paired-bootstrap CIs in the same report:
  vs_linear = m(Qq) - m(Lq), fpchosen_vs_linear = m(Qf) - m(Lq), fp_vs_linear = m(Ff) - m(Lf).
- Reported as post hoc in the paper, wherever it appears.
