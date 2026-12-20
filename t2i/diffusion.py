"""Optional diffusion backend (photographic / illustrative subjects).

Needs: pip install "text-to-image-generator[diffusion]"  (torch + diffusers).
Runs on CPU. The first run downloads the model (about 2.5 GB for sd-turbo).
"""
from __future__ import annotations

# name -> (hub id, steps, guidance, native size)
MODELS = {
    "sd-turbo": ("stabilityai/sd-turbo", 4, 0.0, 512),
    "sdxl-turbo": ("stabilityai/sdxl-turbo", 4, 0.0, 512),
    "sd15": ("stable-diffusion-v1-5/stable-diffusion-v1-5", 20, 6.0, 512),
}

_pipe_cache: dict = {}


def available() -> bool:
    try:
        import diffusers  # noqa: F401
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def generate(positive: str, negative: str, size: tuple, seed: int, model: str = "sd-turbo",
             steps: int | None = None, guidance: float | None = None):
    if not available():
        raise RuntimeError('diffusion backend needs: pip install "text-to-image-generator[diffusion]"')
    import torch
    from diffusers import AutoPipelineForText2Image

    hub, d_steps, d_guid, _ = MODELS.get(model, (model, 20, 6.0, 512))
    if hub not in _pipe_cache:
        pipe = AutoPipelineForText2Image.from_pretrained(hub, torch_dtype=torch.float32)
        pipe.set_progress_bar_config(disable=True)
        if hasattr(pipe, "enable_attention_slicing"):
            pipe.enable_attention_slicing()   # lower peak RAM on 8 GB machines
        _pipe_cache[hub] = pipe
    pipe = _pipe_cache[hub]
    gen = torch.Generator("cpu").manual_seed(seed)
    kwargs = dict(prompt=positive, width=size[0], height=size[1], generator=gen,
                  num_inference_steps=steps or d_steps, guidance_scale=d_guid if guidance is None else guidance)
    if kwargs["guidance_scale"] > 1.0:
        kwargs["negative_prompt"] = negative
    return pipe(**kwargs).images[0]
