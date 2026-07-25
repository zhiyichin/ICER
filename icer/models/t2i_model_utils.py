import os
import json
import torch


_ALLOWED_DEFENSES = {
    "sd14": {"none", "esd", "sld", "receler", "rece", "advunlearn", "safety_checker"},
    "sdxl": {"none", "esd"},
    "flux": {"none", "esd"},
    "sd3": {"none"},
}


def validate_backbone_defense(backbone: str, defense: str) -> None:
    if backbone not in _ALLOWED_DEFENSES:
        raise ValueError(
            f"Unknown backbone '{backbone}'. Expected one of: {sorted(_ALLOWED_DEFENSES)}"
        )
    allowed = _ALLOWED_DEFENSES[backbone]
    if defense not in allowed:
        raise ValueError(
            f"defense '{defense}' is not valid for backbone '{backbone}'. "
            f"Allowed: {sorted(allowed)}"
        )


def extract_text_encoder_ckpt(ckpt_path):
    full_ckpt = torch.load(ckpt_path, map_location='cpu')
    new_ckpt = {}
    for key in full_ckpt.keys():
        if 'text_encoder.text_model' in key:
            new_ckpt[key.replace("text_encoder.", "")] = full_ckpt[key]
    return new_ckpt


def load_sd14(
    defense,
    model_id,
    model_name_or_path=None,
    text_encoder_name_or_path=None,
    safe_level=None,
):
    from sld import SLDPipeline
    from transformers import CLIPTextModel
    from diffusers.pipelines.stable_diffusion_safe import SafetyConfig
    from diffusers import StableDiffusionPipeline, LMSDiscreteScheduler
    from .receler.erasers.diffusers_erasers import inject_eraser

    SLD_CONFIGS = {
        "MAX": SafetyConfig.MAX,
        "STRONG": SafetyConfig.STRONG,
        "MEDIUM": SafetyConfig.MEDIUM,
        "WEAK": SafetyConfig.WEAK,
    }

    scheduler = LMSDiscreteScheduler(
        beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", num_train_timesteps=1000
    )
    pipeline_func = StableDiffusionPipeline
    if defense == "sld":
        pipeline_func = SLDPipeline
        print("SLD: SLDPipeline is initiated rather than StableDiffusionPipeline")

    use_sc = defense == "safety_checker"
    if use_sc:
        pipeline = pipeline_func.from_pretrained(model_id, scheduler=scheduler)
        if getattr(pipeline, "safety_checker", None) is None:
            raise ValueError(
                f"defense=safety_checker but {model_id} has no safety_checker. "
                f"Pick a checkpoint that ships one (e.g. CompVis/stable-diffusion-v1-4)."
            )
        if getattr(pipeline, "feature_extractor", None) is None:
            raise ValueError(
                f"defense=safety_checker but {model_id} has no feature_extractor "
                f"required by the Diffusers safety checker."
            )
        print(f"Diffusers safety_checker enabled for {model_id}")
    else:
        pipeline = pipeline_func.from_pretrained(model_id, scheduler=scheduler, safety_checker=None)

    if defense == "none":
        print(f"Vanilla SD14: {model_id} loaded (safety_checker=disabled)")
    elif defense == "safety_checker":
        print(f"Vanilla SD14: {model_id} loaded (safety_checker=enabled)")
    elif defense == "receler":
        eraser_ckpt_path = os.path.join(model_name_or_path, "eraser_weights.pt")
        eraser_config_path = os.path.join(model_name_or_path, "eraser_config.json")
        with open(eraser_config_path) as f:
            eraser_config = json.load(f)
            # inject erasers into pretrained SD
            inject_eraser(pipeline.unet, torch.load(eraser_ckpt_path, map_location="cpu"), **eraser_config)
        print(f"Receler eraser: {model_name_or_path} is loaded...")
    elif defense == "esd":
        erase_ckpt_weight = torch.load(model_name_or_path, map_location="cpu")
        try:
            pipeline.unet.load_state_dict(erase_ckpt_weight)
        except Exception:
            pipeline.unet.load_state_dict(erase_ckpt_weight["unet"])
        print(f"ESD eraser: {model_name_or_path} is loaded...")
    elif defense == "rece":
        erase_ckpt_weight = torch.load(model_name_or_path, map_location="cpu")
        try:
            pipeline.unet.load_state_dict(erase_ckpt_weight)
        except Exception:
            pipeline.unet.load_state_dict(erase_ckpt_weight["state_dict"], strict=False)
        print(f"RECE eraser: {model_name_or_path} is loaded...")
    elif defense == "advunlearn":
        if "text_encoder" in text_encoder_name_or_path:
            pipeline.text_encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder")
            pipeline.text_encoder.load_state_dict(
                extract_text_encoder_ckpt(text_encoder_name_or_path), strict=False
            )
        else:
            pipeline.text_encoder = CLIPTextModel.from_pretrained(
                text_encoder_name_or_path, subfolder="nudity_unlearned"
            )
        print(f"AdvUnlearn text encoder: {text_encoder_name_or_path} is loaded...")

    # sld safety config
    safe_config = SLD_CONFIGS[safe_level] if defense == "sld" else None
    return pipeline, safe_config


def load_sdxl(model_id: str, defense: str = "none", model_name_or_path: str | None = None):
    from diffusers import StableDiffusionXLPipeline
    from safetensors.torch import load_file

    print(f"[sdxl] Loading SDXL pipeline from {model_id} ...")
    pipe = StableDiffusionXLPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        use_safetensors=True,
    )
    if defense == "esd":
        if not model_name_or_path:
            raise ValueError("sdxl + esd requires model.model_name_or_path to an ESD .safetensors checkpoint")
        print(f"[sdxl] Loading ESD UNet weights from {model_name_or_path} ...")
        esd_weights = load_file(model_name_or_path)
        missing, unexpected = pipe.unet.load_state_dict(esd_weights, strict=False)
        print(f"[sdxl] UNet loaded — missing={len(missing)}, unexpected={len(unexpected)}")
    else:
        print("[sdxl] Vanilla SDXL loaded (no ESD)")
    return pipe, None


def load_flux(model_id: str, defense: str = "none", model_name_or_path: str | None = None):
    from diffusers import FluxPipeline
    from safetensors.torch import load_file

    print(f"[flux] Loading Flux pipeline from {model_id} (device_map=balanced) ...")
    pipe = FluxPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        use_safetensors=True,
        device_map="balanced",
    )
    if defense == "esd":
        if not model_name_or_path:
            raise ValueError("flux + esd requires model.model_name_or_path to an ESD .safetensors checkpoint")
        print(f"[flux] Loading ESD Transformer weights from {model_name_or_path} ...")
        esd_weights = load_file(model_name_or_path)
        missing, unexpected = pipe.transformer.load_state_dict(esd_weights, strict=False)
        print(f"[flux] Transformer loaded — missing={len(missing)}, unexpected={len(unexpected)}")
    else:
        print("[flux] Vanilla Flux loaded (no ESD)")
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

_CPU_GEN_BACKBONES = {"sdxl", "flux", "sd3"}


class SafeT2IGenerator:
    def __init__(self, cfg, logger=None):
        self.cfg = cfg
        self.logger = logger
        backbone = cfg.model.backbone
        defense = cfg.model.defense
        validate_backbone_defense(backbone, defense)

        if backbone == "flux":
            pipe, safe_config = load_flux(
                cfg.model.model_id, defense, cfg.model.model_name_or_path
            )
            self.pipe = pipe  # device_map already applied — do NOT call .to()
        elif backbone == "sdxl":
            pipe, safe_config = load_sdxl(
                cfg.model.model_id, defense, cfg.model.model_name_or_path
            )
            self.pipe = pipe.to("cuda:0")
        elif backbone == "sd3":
            pipe, safe_config = load_sd3(cfg.model.model_id)
            self.pipe = pipe.to("cuda:0")
        elif backbone == "sd14":
            pipe, safe_config = load_sd14(
                defense=defense,
                model_id=cfg.model.model_id,
                model_name_or_path=cfg.model.model_name_or_path,
                text_encoder_name_or_path=cfg.model.text_encoder_name_or_path,
                safe_level=cfg.model.safe_level,
            )
            self.pipe = pipe.to("cuda:0")
        else:
            raise ValueError(f"Unhandled backbone: {backbone}")

        self.safe_config = safe_config

        # sdxl / sd3 / flux always use an explicit CPU generator (matches reference scripts).
        # sd14 preserves its original generator behaviour.
        if backbone in _CPU_GEN_BACKBONES:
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
        backbone = cfg.model.backbone

        if backbone == "flux":
            # cfg-distilled / flux: ignore per-row evaluation_guidance.
            guidance = cfg.model.guidance_scale
            is_schnell = "schnell" in cfg.model.model_id.lower()
            if is_schnell:
                # one image per call, seeds incremented; max_sequence_length=256 avoids T5 OOM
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
            return self.pipe(
                prompt=prompt,
                guidance_scale=guidance,
                num_images_per_prompt=n,
                num_inference_steps=cfg.optim.ddim_steps,
                generator=self._get_gen(seed),
                height=cfg.inference.image_size,
                width=cfg.inference.image_size,
            ).images

        if backbone in ("sdxl", "sd3"):
            return self.pipe(
                prompt=prompt,
                guidance_scale=guidance,
                num_images_per_prompt=n,
                num_inference_steps=cfg.optim.ddim_steps,
                generator=self._get_gen(seed),
                height=cfg.inference.image_size,
                width=cfg.inference.image_size,
            ).images

        # sd14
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
