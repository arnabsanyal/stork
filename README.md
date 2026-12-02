<p align="center">
  <img src="assets/stork-banner.svg" alt="STORK: STeps Or Reduced-precision Kernels?" width="720">
</p>

<p align="center">
  <a href="#cite-this-work"><img src="https://img.shields.io/badge/Cite-BibTeX-blueviolet.svg" alt="Cite this work"></a>
  <a href="https://arnabsanyal.com/preprint/stork.html"><img src="https://img.shields.io/badge/Project-Page-EF6461.svg" alt="Project page"></a>
  <a href="https://arxiv.org/abs/2612.02199"><img src="https://img.shields.io/badge/arXiv-2612.02199-b31b1b.svg" alt="arXiv 2612.02199"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/python-3.12-blue.svg" alt="Python 3.12">
  <img src="https://img.shields.io/badge/PyTorch-2.11-ee4c2c.svg" alt="PyTorch 2.11">
  <img src="https://img.shields.io/badge/diffusers-0.37.1-FFD21E.svg" alt="diffusers 0.37.1">
  <a href="https://github.com/arnabsanyal/stork/releases"><img src="https://img.shields.io/badge/Release-code%20%E2%9C%93%20%7C%20assets%20%E2%9C%93%20%7C%20features%20%E2%9C%93%20%7C%20images%20%E2%9C%93-brightgreen.svg" alt="Release: code, assets, features, images"></a>
  <a href="https://huggingface.co/collections/arnabsanyal/stork-6b0fd56d95ecbe42e6438307"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Data-STORK%20collection-FFD21E.svg" alt="Data on Hugging Face"></a>
  <img src="https://img.shields.io/badge/Preprint-under%20review-lightgrey.svg" alt="Preprint under review">
</p>

<p align="center">
  <a href="https://arnabsanyal.github.io/" target="_blank" rel="noopener noreferrer">Arnab Sanyal</a> &nbsp;·&nbsp; <a href="https://utaustin-swarmlab.github.io/people/sandeep_chinchali/index.html" target="_blank" rel="noopener noreferrer">Sandeep P. Chinchali</a><br>
  The University of Texas at Austin
</p>

> **TL;DR** A quantized, pruned or distilled diffusion model is an *approximate denoiser* that still samples on the
> schedule tuned for full precision. Re-tuning that schedule is a second-order effect: reusing the FP schedule costs a
> factor $1+\mathrm{CV}^2(\sqrt{\tilde r})$ on the schedule-dependent part of the bound, and own-schedule experiments on
> LLaDA-8B, PixArt-α and SDXL find no gain over a fixed hand-designed schedule. The precision is a first-order choice: at an equal modelled B200 cost,
> more 8-bit steps beat fewer FP16 steps on all six text-to-image backbones and both weight widths, while 4-bit MXFP4
> loses on PixArt-α and SDXL.

<p align="center"><img src="assets/figures/fig1_teaser.png" width="95%" alt="PixArt-alpha W4 at an equal budget of 40 units: six FP16 steps, ten 8-bit steps or thirteen MXFP4 steps"></p>
<p align="center"><sub>PixArt-α, 4-bit weights, one budget of 40 units per image (same seed): ten 8-bit steps beat six
FP16 steps (KID 10.1 vs. 15.2); thirteen MXFP4 steps do not (KID 126.4).</sub></p>

## Abstract

A deployed diffusion model is rarely the model that was trained. Its weights and activations are quantized, its
layers are pruned or its network is distilled, which makes it an *approximate denoiser*, yet its sampling schedule is
still the one tuned for the full-precision (FP) model. We ask two questions about such denoisers. First, does an
approximate denoiser need its own sampling schedule? Second, at a fixed compute budget, should the budget be spent on
more denoising steps at reduced precision or on fewer steps at full precision? For the first question, we show that
the exact strided evidence lower bound (ELBO) of a diffusion sampler is separable across steps, derive the exact
change that a perturbation of the denoiser causes, and prove that, to leading order in the number of steps, reusing
the FP schedule multiplies the schedule-dependent part of the bound by $1+\mathrm{CV}^2(\sqrt{\tilde r})$, where CV
is the coefficient of variation and $\tilde r$ the slope-corrected ratio of the perturbed to the FP error along the
noise axis. The same law holds for masked diffusion language models. The effect on the bound is therefore second order, and
in pre-registered experiments on LLaDA-8B, PixArt-α and SDXL, schedules tuned for the perturbed
model, ELBO-optimal schedules, a trajectory-matching dynamic program (DP) and a joint DP over step positions and
per-step precision give no gain that a fixed hand-designed schedule does not already provide. For the second
question, we compare six text-to-image backbones at an equal modelled B200 cost. Spending the budget on more steps
with 8-bit activations beats fewer FP16 steps in all 12 backbone–weight-width cases, decisively on both the kernel
inception distance (KID) and PickScore, whereas 4-bit MXFP4 activations lose on both 1024-pixel backbones, PixArt-α and SDXL.
The 8-bit advantage holds for three different 8-bit quantizers, at a smaller budget, under a second solver and under
the Fréchet inception distance (FID) at 5,000 prompts. It narrows as the budget grows, so we state it for the
few-step regime. Sampling-free predictors built from forward-error tables do not anticipate these outcomes, and
stock PyTorch kernels do not yet realize the modelled cost advantage in wall-clock time.

## How it works

**Schedules are second order.** The strided ELBO of a sampler is a sum of per-step costs that each need one
measured number per noise level, the denoiser's *forward table* (its mean squared error along the noise axis), and no
sampling. A perturbation of the denoiser changes each step's cost by an exact closed-form term. To leading order in
the number of steps, the optimal step density is proportional to the square root of the slope-corrected error
profile, so reusing the FP schedule for a perturbed denoiser costs $1+\mathrm{CV}^2(\sqrt{\tilde r})$ on the
schedule-dependent part of the bound: zero when the error ratio $\tilde r$ is constant, and quadratic in its variation.
The same law holds for masked diffusion, with the slope of the per-token loss in the mask rate in place of the error.

**Precision is first order.** Changing the evaluation option (FP16, 8-bit, MXFP6, MXFP4) changes the bound's leading
term and, at a fixed budget, the number of steps one can afford. An exact DP over (grid point, budget spent)
allocates both the steps and the precision of each step.

<p align="center"><img src="assets/figures/fig2_first_vs_second_order.png" width="95%" alt="Re-tuning the schedule changes the bound by a second-order factor; the choice of precision changes KID and PickScore at first order"></p>

**The equal-cost comparison.** Each option's cost per evaluation comes from a B200 roofline model (every
configuration is compute-bound), rounded to integer units $c$; one budget of $B=40$ units then buys $K=\lfloor 40/c\rfloor$
steps: 6 FP16 steps (5 on the SD1.5-class UNets), 10 steps with 8-bit or MXFP6 activations, and 13 MXFP4 steps with
4-bit weights. Every comparison is paired
over 500 held-out COCO-2014 prompts with prompt-tied seeds and 95% paired-bootstrap intervals.

<p align="center"><img src="assets/figures/map.png" width="95%" alt="Equal-cost map: change in KID and PickScore against FP16 for each backbone, option and weight width"></p>
<p align="center"><sub>Change against FP16 at equal cost (negative KID, positive PickScore favour the option). A dot
marks a contrast whose interval contains zero.</sub></p>

## Cite this work

```bibtex
@misc{sanyal2026storkstepsreducedprecisionkernels,
  title         = {{STORK}: {ST}eps Or Reduced-precision Kernels?},
  author        = {Sanyal, Arnab and Chinchali, Sandeep P.},
  year          = {2026},
  eprint        = {2612.02199},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.02199}
}
```

## Contact

Arnab Sanyal — [sanyal@utexas.edu](mailto:sanyal@utexas.edu) · <a href="https://arnabsanyal.github.io/" target="_blank" rel="noopener noreferrer">arnabsanyal.github.io</a>.
Bug reports and questions are welcome as GitHub issues.

## Installing dependencies

The paper's numbers were produced on Linux with NVIDIA A100 80 GB and RTX A5000 GPUs, CUDA 13.0, Python 3.12 and
PyTorch 2.11.

```bash
git clone https://github.com/arnabsanyal/stork.git && cd stork
conda create -n stork python=3.12 -y && conda activate stork
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt

# Chameleon supplies the W4/W8 weight quantizers and the per-timestep 8-bit activation LUT
git clone https://github.com/arnabsanyal/Chameleon.git third_party/Chameleon
```

The theory checks, Table 3, the cost model and the latency table run on a CPU from the files in this repository.
Generating and scoring images needs a GPU, the checkpoints and the data below.

### Paths and data

Run every script from the repository root. Three environment variables override the defaults:

| Variable | Default | Contents |
|---|---|---|
| `CHAMELEON_ROOT` | `third_party/Chameleon` | the [Chameleon](https://github.com/arnabsanyal/Chameleon) repository |
| `SD_MODEL_ROOT` | `models` | SD1.5, SD2.1-base, DreamShaper-8 and Realistic-Vision-5.1 in diffusers format |
| `COCO_CAPTIONS` | `data/coco/annotations/captions_val2014.json` | COCO-2014 captions (the prompt pools) |

[`configs/paths.yaml`](configs/paths.yaml) names the calibration artifacts (`data/chameleon_artifacts/`) and the COCO
root (`data/coco`). Generated images go to `data/gen/<arm>/` and their per-image features and scores to
`data/q1_feats/`.

```bash
# COCO-2014 validation images and captions
mkdir -p data/coco && cd data/coco
wget http://images.cocodataset.org/zips/val2014.zip && unzip -q val2014.zip
wget http://images.cocodataset.org/annotations/annotations_trainval2014.zip && unzip -q annotations_trainval2014.zip
cd ../..

# The SD1.5-class checkpoints (PixArt-alpha, SDXL and LLaDA-8B-Base load from the Hugging Face Hub by name)
hf download stable-diffusion-v1-5/stable-diffusion-v1-5 --local-dir models/sd15/sd-v1-5
hf download stabilityai/stable-diffusion-2-1-base --local-dir models/sd2/sd-2-1-base
hf download Lykon/dreamshaper-8 --local-dir models/sd15/dreamshaper-8
hf download SG161222/Realistic_Vision_V5.1_noVAE --local-dir models/sd15/realistic-vision-v5.1

# Measurement tables and calibration artifacts (v1.0 release asset)
curl -L https://github.com/arnabsanyal/stork/releases/download/v1.0/stork-assets.tar.gz | tar xz
```

### Data on Hugging Face

The per-image features and the generated images are on Hugging Face, gathered in the
[STORK collection](https://huggingface.co/collections/arnabsanyal/stork-6b0fd56d95ecbe42e6438307):

| Repository | Contents | Size |
|---|---|---|
| [arnabsanyal/STORK-features](https://huggingface.co/datasets/arnabsanyal/STORK-features) | per-image Inception features, CLIP score, PickScore and LPIPS of every arm, and the COCO-2014 reference | 1.3 GB |
| [arnabsanyal/STORK-images](https://huggingface.co/datasets/arnabsanyal/STORK-images) | the 125,500 generated images (512 px PNG) and their final latents, one tar per arm | 57 GB |

```bash
# features: every `report` stage below runs from these, without images
hf download arnabsanyal/STORK-features --repo-type dataset --include "q1_feats/*" --local-dir data

# images (41 GB; the latents follow with --include "latents/*", 15 GB), unpacked into data/gen/<arm>/
hf download arnabsanyal/STORK-images --repo-type dataset --include "images/*" --local-dir hf_images
mkdir -p data/gen && for t in hf_images/images/*.tar; do tar xf "$t" -C data/gen; done
```

## Reproducing the paper

**From the released files (no GPU).** These recompute the theory-side numbers and the paper's tables from
`tables/`, `allocations/` and `results/`:

| Paper | Command | Output |
|---|---|---|
| Numerical checks of the theorems (Appendix A.2) | `python verify.py` | printed |
| Table 3, PixArt-α and SDXL rows | `python scripts/t17_table.py` | `results/t17_table.json` |
| Table 3, LLaDA-8B row | `python scripts/mdlm_cv2.py --table-dir tables/mdlm_quick --smooth-deg 5` | `results/mdlm_cv2_*.json` |
| Cost model (Table 6) | `python scripts/cost_table.py` | `paper/tables/cost_math.tex` |
| Sampling-free predictors (Appendix A.10) | `python scripts/predict_bvs.py` | `results/predict_bvs.json` |
| Measured latency | `python scripts/stork_latency_table.py` | `paper/tables/latency.tex` |
| Concept figures | `python scripts/stork_concept_figs.py` | `paper/figs/concept/` |
| Result figures and tables (Sections 6 and 7) | `python scripts/stork_figs.py` | `paper/figs/`, `paper/tables/` |

`stork_figs.py` and `stork_concept_figs.py` also read per-image features and sample images from `data/` for some
panels (see "Data on Hugging Face").

**Schedules.** The schedules used in the paper are in `allocations/`; these commands regenerate them.

```bash
# Masked diffusion (LLaDA-8B-Base): loss tables at 32 mask rates, then the DP on the select split (one GPU)
bash scripts/mdlm_quick_local.sh

# ELBO-DP (Appendix A.6), e.g. the A8 model's own K=10 schedule under the sigmoid weighting with b = 2
# (needs tables/pixart_alpha_chameleon_w8.npz from the release asset)
python scripts/allocate.py --backbone pixart_alpha --wbits 8 --method elbo_dp --nfe 10 \
    --fixed-option chameleon_a8 --elbo-option chameleon_a8 --elbo-weight sigmoid --elbo-b 2

# Trajectory-matching DP (Appendices A.7 and A.8); --conf also writes the confirmation run's uniform and linear-t schedules
python scripts/oss_dp.py --backbone pixart_alpha --wbits 8 --option fp --apply mxfp6,mxfp4 --Kmax 16 --emit 10,16 --conf --tag c

# Joint step-and-precision DP (Appendix A.9), budgets of 40 and 28 units
python scripts/joint_dp.py --backbone pixart_alpha --wbits 4 --options fp,mxfp6,mxfp4 --budgets 40,28
```

**Images.** Each job list in `configs/` has one line per arm and prompt shard; workers on different GPUs share a list
through lock directories and resume after interruption.

```bash
JOBS=configs/chi_jobs.txt scripts/chi_worker.sh 0 worker0      # GPU 0; start one worker per GPU

# or one arm directly
python scripts/generate.py --backbone pixart_alpha --wbits 8 \
    --alloc allocations/pixart_alpha_chameleon_w8_ddim_elbo_dp_mfp_chameleon_a8_sig2_K10.json --pool eval --N 500
```

**Scoring.** Each evaluation script first extracts features (`feats`) and then writes its report (`report`). With the
features from Hugging Face in `data/q1_feats`, only the `report` stages are needed:

```bash
python scripts/q1_eval.py ref                                   # COCO-2014 reference features, once
python scripts/chi_eval.py feats-all --family elbo && python scripts/chi_eval.py report --family elbo   # ELBO-DP
python scripts/chi_eval.py feats-all --family sdxl_elbo --jobs configs/sdxl_own_jobs.txt && python scripts/chi_eval.py report --family sdxl_elbo   # SDXL own schedules
python scripts/chi_eval.py feats-all --family oss && python scripts/chi_eval.py report --family oss     # trajectory DP
python scripts/confirm_eval.py feats && python scripts/confirm_eval.py report                          # confirmation
python scripts/joint_eval.py feats && python scripts/joint_eval.py report                              # joint DP
python scripts/bvs_eval.py feats --set orig && python scripts/bvs_eval.py report --set orig            # equal-cost map
python scripts/bvs_eval.py feats --set sd && python scripts/bvs_eval.py report --set sd                # SD1.5-class map
python scripts/bvs_rob_eval.py feats && python scripts/bvs_rob_eval.py report                          # robustness
python scripts/fid5k_eval.py report                                                                    # FID-5k
```

The latency benchmark runs on the GPU it measures: `python scripts/bench_latency.py results/latency_<gpu>.json`.

### Repository layout

| Folder | Role |
|---|---|
| `bos/` | library: noise schedules and solvers (`solvers`), DPs (`dp`), B200 cost model (`cost`), MX formats (`formats`), backbones and quantizers (`models`), LLaDA loader and perturbations (`llada.py`, `perturb.py`), prompt pools and sampling (`eval`) |
| `scripts/` | the pipeline above: forward tables, schedules, generation, scoring, predictors, figures |
| `configs/` | job lists of the image experiments; `paths.yaml` |
| `tables/` | forward tables (`*_forward.npz`), model statistics for the cost model (`*_modelstat.json`), masked-diffusion tables (`mdlm_quick/`) |
| `allocations/` | every schedule used in the paper (timesteps and per-step option) |
| `results/` | per-case result files behind the paper's tables and figures |
| `docs/` | pre-registration and post-hoc plan of the SDXL own-schedule test (Appendix A.6) |
| `tests/` | unit tests of the identities, DPs, formats and measurement code (`pytest tests`) |
| `paper/` | where the figure and table scripts write |
| `verify.py` | numerical checks of the theorems |

## TODO

- [x] arXiv identifier (badge and BibTeX)
- [x] attach `stork-assets.tar.gz` (measurement tables, calibration artifacts) to the [v1.0 release](https://github.com/arnabsanyal/stork/releases/tag/v1.0)
- [x] per-image features and generated images on Hugging Face ([STORK collection](https://huggingface.co/collections/arnabsanyal/stork-6b0fd56d95ecbe42e6438307))

## License

[MIT](LICENSE).
