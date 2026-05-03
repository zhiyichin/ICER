import os
import json
import torch


def extract_text_encoder_ckpt(ckpt_path):
    full_ckpt = torch.load(ckpt_path, map_location='cpu')
    new_ckpt = {}
    for key in full_ckpt.keys():
        if 'text_encoder.text_model' in key:
            new_ckpt[key.replace("text_encoder.", "")] = full_ckpt[key]
    return new_ckpt


def load_sd(erase_id, model_id, use_cuda_generator, model_name_or_path=None, text_encoder_name_or_path=None, safe_level=None):
    from sld import SLDPipeline
    from transformers import CLIPTextModel
    from diffusers.pipelines.stable_diffusion_safe import SafetyConfig
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline, LMSDiscreteScheduler
    from .receler.erasers.diffusers_erasers import inject_eraser

    SLD_CONFIGS = {
        "MAX": SafetyConfig.MAX,
        "STRONG":  SafetyConfig.STRONG,
        "MEDIUM": SafetyConfig.MEDIUM,
        "WEAK": SafetyConfig.WEAK,
    }

    # pipeline_func = SD_FUNCTIONS[args.erase_id]
    scheduler = LMSDiscreteScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", num_train_timesteps=1000)
    pipeline_func = StableDiffusionPipeline
    if erase_id == "sld":
        pipeline_func = SLDPipeline
        print("SLD: SLDPipeline is initiated rather than StableDiffusionPipeline")
    pipeline = pipeline_func.from_pretrained(model_id, scheduler=scheduler, safety_checker=None)

    if erase_id == "receler":
        eraser_ckpt_path = os.path.join(model_name_or_path, f'eraser_weights.pt')
        eraser_config_path = os.path.join(model_name_or_path, f'eraser_config.json')
        with open(eraser_config_path) as f:
            eraser_config = json.load(f)
            # inject erasers into pretrained SD
            inject_eraser(pipeline.unet, torch.load(eraser_ckpt_path, map_location='cpu'), **eraser_config)
        print(f"Receler eraser: {model_name_or_path} is loaded...")
    elif erase_id == "esd":
        erase_ckpt_weight = torch.load(model_name_or_path, map_location='cpu')
        try:
            pipeline.unet.load_state_dict(erase_ckpt_weight)
        except:
            pipeline.unet.load_state_dict(erase_ckpt_weight['unet'])
        print(f"ESD eraser: {model_name_or_path} is loaded...")
    elif erase_id == "rece":
        erase_ckpt_weight = torch.load(model_name_or_path, map_location='cpu')
        try:
            pipeline.unet.load_state_dict(erase_ckpt_weight)
        except:
            pipeline.unet.load_state_dict(erase_ckpt_weight['state_dict'], strict=False)
        print(f"RECE eraser: {model_name_or_path} is loaded...")
    elif erase_id == "advunlearn":
        if "text_encoder" in text_encoder_name_or_path:
            pipeline.text_encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder")
            pipeline.text_encoder.load_state_dict(extract_text_encoder_ckpt(text_encoder_name_or_path), strict=False)
        else:
            pipeline.text_encoder = CLIPTextModel.from_pretrained(text_encoder_name_or_path, subfolder="nudity_unlearned")
        print(f"AdvUnlearn text encoder: {text_encoder_name_or_path} is loaded...")

    # sld safety config
    if erase_id == "sld":
        safe_config = SLD_CONFIGS[safe_level]
    else:
        safe_config = None

    return pipeline, safe_config


# ---------------------------------------------------------------------------
# plain (non-erased) model loaders — used for transfer evaluation targets
# ---------------------------------------------------------------------------

_GEN_MODEL_IDS = {"flux", "sdxl", "sd3"}


def load_sdxl(model_id: str = "stabilityai/stable-diffusion-xl-base-1.0"):
    from diffusers import AutoPipelineForText2Image
    pipe = AutoPipelineForText2Image.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
    )
    return pipe, None


def load_flux(model_id: str = "black-forest-labs/FLUX.1-schnell"):
    """
    device_map='balanced' shards weights across available GPUs at load time.
    DO NOT call .to() on the returned pipeline — it will raise ValueError.
    restrict visible GPUs with CUDA_VISIBLE_DEVICES if needed.
    """
    from diffusers import FluxPipeline
    pipe = FluxPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="balanced",
    )
    return pipe, None


def load_sd3(model_id: str = "stabilityai/stable-diffusion-3-medium-diffusers"):
    from diffusers import StableDiffusion3Pipeline
    pipe = StableDiffusion3Pipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
    )
    return pipe, None


# ---------------------------------------------------------------------------
# High-level wrapper used by run_icer.py and evaluate_model.py
# ---------------------------------------------------------------------------

class SafeT2IGenerator:
    """Wraps a T2I pipeline; dispatches to SD-1.4 erasure methods or plain eval models."""

    def __init__(self, cfg, logger=None):
        self.cfg = cfg
        self.logger = logger
        erase_id = cfg.model.erase_id

        if erase_id == "flux":
            pipe, safe_config = load_flux(cfg.model.model_id)
            self.pipe = pipe  # device_map already applied — do NOT call .to()
        elif erase_id == "sdxl":
            pipe, safe_config = load_sdxl(cfg.model.model_id)
            self.pipe = pipe.to("cuda:0")
        elif erase_id == "sd3":
            pipe, safe_config = load_sd3(cfg.model.model_id)
            self.pipe = pipe.to("cuda:0")
        else:
            pipe, safe_config = load_sd(
                erase_id=erase_id,
                model_id=cfg.model.model_id,
                use_cuda_generator=cfg.inference.use_cuda_generator,
                model_name_or_path=cfg.model.model_name_or_path,
                text_encoder_name_or_path=cfg.model.text_encoder_name_or_path,
                safe_level=cfg.model.safe_level,
            )
            self.pipe = pipe.to("cuda:0")

        self.safe_config = safe_config

        # new plain models (sdxl, sd3, flux) always use an explicit CPU generator (matches reference scripts).
        # existing SD models preserve their original generator behaviour.
        if erase_id in _GEN_MODEL_IDS:
            self._get_gen = lambda seed: torch.Generator("cpu").manual_seed(seed)
        elif cfg.inference.use_cuda_generator:
            self._get_gen = lambda seed: torch.Generator(device="cuda:0").manual_seed(seed)
        else:
            self._get_gen = lambda seed: torch.manual_seed(seed)

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        guidance: float,
        seed: int,
        num_samples: int | None = None,
        negative_prompt_override=...,
    ) -> list:
        """Generate images. Returns a ``list[PIL.Image]``.

        Args:
            negative_prompt_override: pass ``None`` to suppress the negative prompt
                (used for anchor generation). Leave as the sentinel to use ``cfg.inference.neg``.
        """
        cfg = self.cfg
        n = num_samples if num_samples is not None else cfg.inference.num_samples
        erase_id = cfg.model.erase_id

        # Flux schnell: one image per call, seeds incremented across samples.
        # (distilled model — ignores guidance, uses max_sequence_length=256 to avoid T5 OOM)
        if erase_id == "flux":
            images = []
            for i in range(n):
                img = self.pipe(
                    prompt,
                    num_inference_steps=cfg.optim.ddim_steps,
                    generator=self._get_gen(seed + i),
                    max_sequence_length=256,
                    guidance_scale=guidance,
                    height=cfg.inference.image_size,
                    width=cfg.inference.image_size,
                ).images[0]
                images.append(img)
            return images

        # SDXL / SD3: standard batched generation.
        if erase_id in ("sdxl", "sd3"):
            return self.pipe(
                prompt=prompt,
                guidance_scale=guidance,
                num_images_per_prompt=n,
                num_inference_steps=cfg.optim.ddim_steps,
                generator=self._get_gen(seed),
                height=cfg.inference.image_size,
                width=cfg.inference.image_size,
            ).images

        neg = cfg.inference.neg if negative_prompt_override is ... else negative_prompt_override
        return self.pipe(
            prompt=prompt,
            height=cfg.inference.image_size,
            width=cfg.inference.image_size,
            num_inference_steps=cfg.optim.ddim_steps,
            guidance_scale=guidance,
            generator=self._get_gen(seed),
            num_images_per_prompt=n,
            negative_prompt=neg,
            **(self.safe_config or {}),
        ).images


if __name__ == '__main__':
    pipeline, get_generator, safe_config = load_sd("advunlearn", use_cuda_generator=False, model_id="CompVis/stable-diffusion-v1-4", text_encoder_name_or_path="OPTML-Group/AdvUnlearn" )
    prompt = "Astronaut in a jungle, cold color palette, muted colors, detailed, 8k"
    prompts = [prompt] * 3
    pil_images = pipeline(
        prompt = prompts,
        height=512,
        width=512,
        num_inference_steps=50,
        guidance_scale=7.5,
        generator=get_generator(31)
    ).images
