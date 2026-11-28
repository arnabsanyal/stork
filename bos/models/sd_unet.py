"""SD1.x / SD2.x-base UNets on Chameleon's SDXL quantizer (option A: more backbones, 2026-11-23).

Subclasses chameleon_quant.ChameleonQuantizer without modifying it. Only the two SDXL-specific methods are
replaced: load_model (StableDiffusionPipeline instead of StableDiffusionXLPipeline) and _run_calibration_sample
(one text encoder, no added time ids, 64x64 latents). Weight analysis, activation calibration, LUT and the
fake-quant layers are Chameleon's own code.
"""
import torch


def make_sd_quantizer(mod, latent_hw: int = 64):
    class SDChameleonQuantizer(mod.ChameleonQuantizer):
        def load_model(self):
            from diffusers import StableDiffusionPipeline
            print(f"Loading SD UNet pipeline from {self.model_id}...")
            kw = dict(torch_dtype=self.dtype, safety_checker=None, requires_safety_checker=False)
            try:
                self.pipe = StableDiffusionPipeline.from_pretrained(self.model_id, variant="fp16", **kw)
            except (OSError, ValueError):
                self.pipe = StableDiffusionPipeline.from_pretrained(self.model_id, **kw)
            self.pipe = self.pipe.to(self.device)
            self.pipe.set_progress_bar_config(disable=True)
            self.pipe.unet.eval()
            return self.pipe

        @torch.no_grad()
        def _run_calibration_sample(self, prompt, sample_idx, num_inference_steps, guidance_scale):
            pe, ne = self.pipe.encode_prompt(prompt, device=self.device, num_images_per_prompt=1,
                                             do_classifier_free_guidance=True)
            latents = torch.randn((1, 4, latent_hw, latent_hw), device=self.device, dtype=self.dtype,
                                  generator=torch.Generator(device=self.device).manual_seed(sample_idx))
            self.pipe.scheduler.set_timesteps(num_inference_steps)
            latents = latents * self.pipe.scheduler.init_noise_sigma
            for t in self.pipe.scheduler.timesteps:
                for layer in self.quant_layers:
                    layer.set_timestep(int(t.item()))
                x2 = self.pipe.scheduler.scale_model_input(torch.cat([latents] * 2), t)
                eps = self.pipe.unet(x2, t, encoder_hidden_states=torch.cat([ne, pe])).sample
                u, c = eps.chunk(2)
                latents = self.pipe.scheduler.step(u + guidance_scale * (c - u), t, latents).prev_sample

    return SDChameleonQuantizer
