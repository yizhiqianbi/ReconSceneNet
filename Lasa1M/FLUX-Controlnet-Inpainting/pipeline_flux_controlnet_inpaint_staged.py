import os
from typing import Any, Callable, Dict, List, Optional, Union

from typing import Tuple
from prompt_cache_utils import (
    build_cache_key, save_prompt_cache, load_prompt_cache, PromptCacheEntry
)

import torch
from transformers import (
    CLIPTextModel,
    CLIPTokenizer,
    T5EncoderModel,
    T5TokenizerFast,
)

from diffusers.pipelines.pipeline_utils import DiffusionPipeline
from diffusers.utils import logging

from pipeline_flux_controlnet_inpaint import FluxControlNetInpaintingPipeline


logger = logging.get_logger(__name__)

PromptLike = Union[str, List[str]]
PromptCacheDict = Dict[str, Union[torch.Tensor, float, int, str, bool, None]]


def _to_device_dtype(
    tensor: Optional[torch.Tensor],
    device: Union[str, torch.device],
    dtype: Optional[torch.dtype] = None,
) -> Optional[torch.Tensor]:
    if tensor is None:
        return None
    target = tensor.to(device)
    if dtype is not None:
        target = target.to(dtype=dtype)
    return target


class FluxControlNetPromptEncoderPipeline(DiffusionPipeline):
    """
    Stage 1 helper pipeline that only holds text/token encoders and produces cached prompt embeddings that can be
    reused by the generation stage. This allows freeing the text encoders before the heavier diffusion step.
    """

    model_cpu_offload_seq = "text_encoder->text_encoder_2"

    def __init__(
        self,
        text_encoder: CLIPTextModel,
        tokenizer: CLIPTokenizer,
        text_encoder_2: T5EncoderModel,
        tokenizer_2: T5TokenizerFast,
    ):
        super().__init__()

        self.register_modules(
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            text_encoder_2=text_encoder_2,
            tokenizer_2=tokenizer_2,
        )

        self.tokenizer_max_length = (
            self.tokenizer.model_max_length
            if hasattr(self, "tokenizer") and self.tokenizer is not None
            else 77
        )

        self._guidance_scale = 1.0

    @property
    def do_classifier_free_guidance(self) -> bool:
        return self._guidance_scale > 1.0

    @classmethod
    def from_pipeline(
        cls,
        pipeline: FluxControlNetInpaintingPipeline,
    ) -> "FluxControlNetPromptEncoderPipeline":
        """
        Builds the stage-1 pipeline by reusing modules from an existing end-to-end pipeline instance.
        """
        return cls(
            text_encoder=pipeline.text_encoder,
            tokenizer=pipeline.tokenizer,
            text_encoder_2=pipeline.text_encoder_2,
            tokenizer_2=pipeline.tokenizer_2,
        )

    def _get_t5_prompt_embeds(
        self,
        prompt: PromptLike,
        num_images_per_prompt: int = 1,
        max_sequence_length: int = 512,
        device: Optional[torch.device] = None,
    ) -> torch.FloatTensor:
        device = device or self._execution_device

        prompt = [prompt] if isinstance(prompt, str) else prompt
        batch_size = len(prompt)

        text_inputs = self.tokenizer_2(
            prompt,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            return_tensors="pt",
        )
        text_input_ids = text_inputs.input_ids
        untruncated_ids = self.tokenizer_2(
            prompt, padding="longest", return_tensors="pt"
        ).input_ids

        if untruncated_ids.shape[-1] >= text_input_ids.shape[-1] and not torch.equal(
            text_input_ids, untruncated_ids
        ):
            removed_text = self.tokenizer_2.batch_decode(
                untruncated_ids[:, self.tokenizer_max_length - 1 : -1]
            )
            logger.warning(
                "The following part of your input was truncated because `max_sequence_length` is set to "
                f"{max_sequence_length} tokens: {removed_text}"
            )

        prompt_embeds = self.text_encoder_2(
            text_input_ids.to(device), output_hidden_states=False
        )[0]

        prompt_embeds = prompt_embeds.to(
            dtype=self.text_encoder_2.dtype, device=device
        )

        _, seq_len, _ = prompt_embeds.shape

        prompt_embeds = prompt_embeds.repeat(1, num_images_per_prompt, 1)
        prompt_embeds = prompt_embeds.view(
            batch_size * num_images_per_prompt, seq_len, -1
        )

        return prompt_embeds

    def _get_clip_prompt_embeds(
        self,
        prompt: PromptLike,
        num_images_per_prompt: int = 1,
        device: Optional[torch.device] = None,
    ) -> torch.FloatTensor:
        device = device or self._execution_device

        prompt = [prompt] if isinstance(prompt, str) else prompt
        batch_size = len(prompt)

        text_inputs = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=self.tokenizer_max_length,
            truncation=True,
            return_tensors="pt",
        )

        text_input_ids = text_inputs.input_ids
        untruncated_ids = self.tokenizer(
            prompt, padding="longest", return_tensors="pt"
        ).input_ids
        if untruncated_ids.shape[-1] >= text_input_ids.shape[-1] and not torch.equal(
            text_input_ids, untruncated_ids
        ):
            removed_text = self.tokenizer.batch_decode(
                untruncated_ids[:, self.tokenizer_max_length - 1 : -1]
            )
            logger.warning(
                "The following part of your input was truncated because CLIP can only handle sequences up to "
                f"{self.tokenizer_max_length} tokens: {removed_text}"
            )

        prompt_embeds = self.text_encoder(
            text_input_ids.to(device), output_hidden_states=False
        ).pooler_output

        prompt_embeds = prompt_embeds.to(
            dtype=self.text_encoder.dtype, device=device
        )

        prompt_embeds = prompt_embeds.repeat(1, num_images_per_prompt, 1)
        prompt_embeds = prompt_embeds.view(batch_size * num_images_per_prompt, -1)

        return prompt_embeds

    @torch.no_grad()
    def encode_prompt(
        self,
        prompt: PromptLike,
        prompt_2: Optional[PromptLike] = None,
        num_images_per_prompt: int = 1,
        max_sequence_length: int = 512,
        negative_prompt: Optional[PromptLike] = None,
        negative_prompt_2: Optional[PromptLike] = None,
        guidance_scale: float = 3.5,
    ):
        device = self._execution_device
        self._guidance_scale = guidance_scale

        prompt = [prompt] if isinstance(prompt, str) else prompt
        batch_size = len(prompt)

        prompt_2 = prompt_2 or prompt
        prompt_2 = [prompt_2] if isinstance(prompt_2, str) else prompt_2

        pooled_prompt_embeds = self._get_clip_prompt_embeds(
            prompt=prompt,
            device=device,
            num_images_per_prompt=num_images_per_prompt,
        )
        prompt_embeds = self._get_t5_prompt_embeds(
            prompt=prompt_2,
            num_images_per_prompt=num_images_per_prompt,
            max_sequence_length=max_sequence_length,
            device=device,
        )

        if self.do_classifier_free_guidance:
            negative_prompt = negative_prompt or ""
            negative_prompt_2 = negative_prompt_2 or negative_prompt

            negative_pooled_prompt_embeds = self._get_clip_prompt_embeds(
                negative_prompt,
                device=device,
                num_images_per_prompt=num_images_per_prompt,
            )
            negative_prompt_embeds = self._get_t5_prompt_embeds(
                negative_prompt_2,
                num_images_per_prompt=num_images_per_prompt,
                max_sequence_length=max_sequence_length,
                device=device,
            )
        else:
            negative_prompt_embeds = None
            negative_pooled_prompt_embeds = None

        text_ids = torch.zeros(batch_size, prompt_embeds.shape[1], 3).to(
            device=device,
            dtype=self.text_encoder.dtype,
        )

        return (
            prompt_embeds,
            pooled_prompt_embeds,
            negative_prompt_embeds,
            negative_pooled_prompt_embeds,
            text_ids,
        )

    @torch.no_grad()
    def prepare_prompt_cache(
        self,
        prompt: PromptLike,
        prompt_2: Optional[PromptLike] = None,
        *,
        negative_prompt: Optional[PromptLike] = None,
        negative_prompt_2: Optional[PromptLike] = None,
        num_images_per_prompt: int = 1,
        max_sequence_length: int = 512,
        guidance_scale: float = 3.5,
        save_path: Optional[Union[str, os.PathLike]] = None,
    ) -> PromptCacheDict:
        """
        Encodes the prompts and optionally persists the cache to disk. The resulting dictionary is compatible with the
        second stage pipeline.
        """

        (
            prompt_embeds,
            pooled_prompt_embeds,
            negative_prompt_embeds,
            negative_pooled_prompt_embeds,
            text_ids,
        ) = self.encode_prompt(
            prompt=prompt,
            prompt_2=prompt_2,
            num_images_per_prompt=num_images_per_prompt,
            max_sequence_length=max_sequence_length,
            negative_prompt=negative_prompt,
            negative_prompt_2=negative_prompt_2,
            guidance_scale=guidance_scale,
        )

        cache: PromptCacheDict = {
            "prompt_embeds": prompt_embeds.detach().cpu(),
            "pooled_prompt_embeds": pooled_prompt_embeds.detach().cpu(),
            "negative_prompt_embeds": (
                negative_prompt_embeds.detach().cpu()
                if negative_prompt_embeds is not None
                else None
            ),
            "negative_pooled_prompt_embeds": (
                negative_pooled_prompt_embeds.detach().cpu()
                if negative_pooled_prompt_embeds is not None
                else None
            ),
            "text_ids": text_ids.detach().cpu(),
            "guidance_scale": guidance_scale,
            "num_images_per_prompt": num_images_per_prompt,
            "max_sequence_length": max_sequence_length,
            "do_classifier_free_guidance": self.do_classifier_free_guidance,
            "dtype": str(prompt_embeds.dtype),
            "version": 1,
        }

        if save_path is not None:
            torch.save(cache, save_path)

        return cache


class FluxControlNetInpaintingStage2Pipeline(FluxControlNetInpaintingPipeline):
    """
    Stage 2 pipeline that consumes cached prompt embeddings to finish the Flux ControlNet inpainting step. The class
    extends the original pipeline but adds utilities for loading prompt caches and skipping the text encoding stage.
    """

    cache_version = 1

    def __init__(
        self,
        scheduler,
        vae,
        text_encoder,
        tokenizer,
        text_encoder_2,
        tokenizer_2,
        transformer,
        controlnet,
    ):
        super().__init__(
            scheduler=scheduler,
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            text_encoder_2=text_encoder_2,
            tokenizer_2=tokenizer_2,
            transformer=transformer,
            controlnet=controlnet,
        )
        self._precomputed_prompt_cache: Optional[PromptCacheDict] = None

    @classmethod
    def from_pipeline(
        cls,
        pipeline: FluxControlNetInpaintingPipeline,
    ) -> "FluxControlNetInpaintingStage2Pipeline":
        """
        Builds the stage-2 pipeline by reusing all modules from an existing end-to-end pipeline instance.
        """
        return cls(
            scheduler=pipeline.scheduler,
            vae=pipeline.vae,
            text_encoder=pipeline.text_encoder,
            tokenizer=pipeline.tokenizer,
            text_encoder_2=pipeline.text_encoder_2,
            tokenizer_2=pipeline.tokenizer_2,
            transformer=pipeline.transformer,
            controlnet=pipeline.controlnet,
        )

    def unload_text_encoders(self):
        """
        Moves the text encoders to CPU to release GPU memory. Call this after preparing the prompt cache.
        """
        modules = (
            getattr(self, "text_encoder", None),
            getattr(self, "text_encoder_2", None),
        )
        for module in modules:
            if module is not None:
                module.to("cpu")
                module.eval()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @staticmethod
    def load_prompt_cache(
        path: Union[str, os.PathLike],
        map_location: Optional[Union[str, torch.device]] = "cpu",
    ) -> PromptCacheDict:
        cache = torch.load(path, map_location=map_location)
        if not isinstance(cache, dict):
            raise ValueError("Prompt cache must be a dictionary saved with torch.save.")
        return cache

    def _prepare_prompt_cache_for_device(
        self,
        cache: PromptCacheDict,
        device: Union[str, torch.device],
        dtype: torch.dtype,
    ) -> PromptCacheDict:
        version = cache.get("version", 1)
        if version != self.cache_version:
            raise ValueError(
                f"Prompt cache version {version} does not match expected {self.cache_version}."
            )

        prepared: PromptCacheDict = dict(cache)
        prepared["prompt_embeds"] = _to_device_dtype(
            cache["prompt_embeds"], device, dtype
        )
        prepared["pooled_prompt_embeds"] = _to_device_dtype(
            cache["pooled_prompt_embeds"], device, dtype
        )
        prepared["negative_prompt_embeds"] = _to_device_dtype(
            cache.get("negative_prompt_embeds"), device, dtype
        )
        prepared["negative_pooled_prompt_embeds"] = _to_device_dtype(
            cache.get("negative_pooled_prompt_embeds"), device, dtype
        )

        text_ids = cache.get("text_ids")
        if text_ids is None:
            raise ValueError("Prompt cache is missing `text_ids`.")
        prepared["text_ids"] = _to_device_dtype(
            text_ids, device, text_ids.dtype if hasattr(text_ids, "dtype") else None
        )

        guidance_scale = float(cache.get("guidance_scale", 1.0))
        prepared["guidance_scale"] = guidance_scale
        if guidance_scale > 1.0 and prepared.get("negative_prompt_embeds") is None:
            raise ValueError(
                "Prompt cache is missing negative prompt embeddings required for classifier-free guidance."
            )

        return prepared

    def encode_prompt(
        self,
        *args,
        **kwargs,
    ):
        if self._precomputed_prompt_cache is not None:
            cache = self._precomputed_prompt_cache
            return (
                cache["prompt_embeds"],
                cache["pooled_prompt_embeds"],
                cache.get("negative_prompt_embeds"),
                cache.get("negative_pooled_prompt_embeds"),
                cache["text_ids"],
            )

        return super().encode_prompt(*args, **kwargs)

    @torch.no_grad()
    def __call__(
        self,
        prompt: Optional[PromptLike] = None,
        prompt_2: Optional[PromptLike] = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
        strength: float = 0.9999,
        num_inference_steps: int = 28,
        timesteps: Optional[List[int]] = None,
        true_guidance_scale: float = 3.5,
        negative_prompt: Optional[PromptLike] = None,
        negative_prompt_2: Optional[PromptLike] = None,
        control_image=None,
        control_mask=None,
        controlnet_conditioning_scale: Union[float, List[float]] = 1.0,
        num_images_per_prompt: Optional[int] = 1,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        latents: Optional[torch.FloatTensor] = None,
        prompt_embeds: Optional[torch.FloatTensor] = None,
        pooled_prompt_embeds: Optional[torch.FloatTensor] = None,
        output_type: Optional[str] = "pil",
        return_dict: bool = True,
        joint_attention_kwargs: Optional[Dict[str, Any]] = None,
        callback_on_step_end: Optional[
            Callable[[int, int, Dict[str, torch.Tensor]], None]
        ] = None,
        callback_on_step_end_tensor_inputs: List[str] = ["latents"],
        max_sequence_length: int = 512,
        *,
        prompt_cache: Optional[Union[PromptCacheDict, str, os.PathLike]] = None,
    ):
        if prompt_cache is not None:
            if isinstance(prompt_cache, (str, os.PathLike)):
                cache_dict = self.load_prompt_cache(prompt_cache)
            else:
                cache_dict = prompt_cache

            device = self._execution_device
            dtype = self.transformer.dtype
            prepared_cache = self._prepare_prompt_cache_for_device(
                cache_dict, device=device, dtype=dtype
            )

            prompt = None
            prompt_2 = None
            negative_prompt = None
            negative_prompt_2 = None

            prompt_embeds = prepared_cache["prompt_embeds"]
            pooled_prompt_embeds = prepared_cache["pooled_prompt_embeds"]
            num_images_per_prompt = prepared_cache.get(
                "num_images_per_prompt", num_images_per_prompt
            )
            true_guidance_scale = prepared_cache.get(
                "guidance_scale", true_guidance_scale
            )

            self._precomputed_prompt_cache = prepared_cache

        try:
            return super().__call__(
                prompt=prompt,
                prompt_2=prompt_2,
                height=height,
                width=width,
                strength=strength,
                num_inference_steps=num_inference_steps,
                timesteps=timesteps,
                true_guidance_scale=true_guidance_scale,
                negative_prompt=negative_prompt,
                negative_prompt_2=negative_prompt_2,
                control_image=control_image,
                control_mask=control_mask,
                controlnet_conditioning_scale=controlnet_conditioning_scale,
                num_images_per_prompt=num_images_per_prompt,
                generator=generator,
                latents=latents,
                prompt_embeds=prompt_embeds,
                pooled_prompt_embeds=pooled_prompt_embeds,
                output_type=output_type,
                return_dict=return_dict,
                joint_attention_kwargs=joint_attention_kwargs,
                callback_on_step_end=callback_on_step_end,
                callback_on_step_end_tensor_inputs=callback_on_step_end_tensor_inputs,
                max_sequence_length=max_sequence_length,
            )
        finally:
            self._precomputed_prompt_cache = None


def split_flux_controlnet_pipeline(
    pipeline: FluxControlNetInpaintingPipeline,
) -> Tuple[
    FluxControlNetPromptEncoderPipeline,
    FluxControlNetInpaintingStage2Pipeline,
]:
    """
    Convenience helper that takes an existing end-to-end pipeline instance and returns a tuple with the encoder
    pipeline (stage 1) and the generation pipeline (stage 2). The caller is responsible for disposing of the original
    pipeline afterwards if the split pipelines will be used in its place.
    """
    encoder = FluxControlNetPromptEncoderPipeline.from_pipeline(pipeline)
    generator = FluxControlNetInpaintingStage2Pipeline.from_pipeline(pipeline)
    return encoder, generator
