"""Chameleon calibration for the SD1.x/SD2.x UNet backbones (option A, 2026-11-23).

Same recipe as Chameleon's cache_calibration.sh for SDXL: SNR-based weight quantization (default skips), then
activation LUT calibration (128 prompts, 20 steps, CFG 7.5, 10 buckets). Writes
data/chameleon_artifacts/<bb>_w<W>a8_{weights,lut}.pt
usage: CHAMELEON_ROOT=... python scripts/calibrate_sd.py <backbone> <wbits>
"""
import importlib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bos.models import BACKBONES, CHAMELEON_ROOT  # noqa: E402
from bos.models.sd_unet import make_sd_quantizer  # noqa: E402

bb, w = sys.argv[1], int(sys.argv[2])
spec = BACKBONES[bb]
sys.path.insert(0, os.path.join(CHAMELEON_ROOT, spec["code"]))
mod = importlib.import_module("chameleon_quant")
q = make_sd_quantizer(mod, spec["latent"][1])(model_id=spec["model_id"], device="cuda", weight_bits=w, num_buckets=10)
out = os.path.join(ROOT, "data", "chameleon_artifacts")
os.makedirs(out, exist_ok=True)
wp, lp = os.path.join(out, f"{bb}_w{w}a8_weights.pt"), os.path.join(out, f"{bb}_w{w}a8_lut.pt")
q.load_model()
q.inject_weight_quantization()
q.save_weight_quantization(wp)
q.calibrate_activations(num_calibration_samples=int(os.environ.get("CALIB_SAMPLES", 128)), num_inference_steps=20,
                        guidance_scale=7.5)
q.save_activation_lut(lp)
q.save_weight_quantization(wp)
print("saved", wp, lp)
