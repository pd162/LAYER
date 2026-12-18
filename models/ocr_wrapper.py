# Supplementary release: extracted/adapted from the supplied source snapshot.
# Packaging changes are documented in docs/CHANGES.md; see THIRD_PARTY_NOTICES.md.
"""
DeepSeek-OCR model wrapper.
Provides a unified interface to the OCR model's vision encoder.
"""

import os
import torch
import torch.nn as nn
from typing import Optional, Tuple
from PIL import Image, ImageOps
import sys
from pathlib import Path


from transformers import AutoModel, AutoTokenizer, AutoConfig, Qwen3VLForConditionalGeneration, AutoModelForImageTextToText
from transformers import Qwen2_5_VLForConditionalGeneration
try:
    from transformers import Qwen3_5ForConditionalGeneration
except ImportError:  # Older transformers versions do not provide this class.
    Qwen3_5ForConditionalGeneration = None

try:
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule
except Exception:
    torch_chunk_gated_delta_rule = None


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


class OCRVisionEncoder(nn.Module):
    """
    Vision encoder wrapper for DeepSeek-OCR and Qwen3-VL.
    """

    def __init__(
        self,
        ocr_model_path: str = "path/to/xxx",
        llm_model_path: str = "path/to/xxx",
        device: str = "cuda",
        freeze_vision: bool = True,
        use_custom_llm: bool = False,
        max_pixels: Optional[int] = None,
    ):
        super().__init__()
        debug_init = os.environ.get("ROT_DEBUG_INIT", "").strip().lower() in {"1", "true", "yes", "y", "on"}
        debug_rank = os.environ.get("LOCAL_RANK", "0")

        def _stage_log(message: str):
            if debug_init:
                print(f"[debug][rank{debug_rank}][ocr-init] {message}", flush=True)

        self.device = device
        self.freeze_vision = freeze_vision
        self.use_custom_llm = use_custom_llm
        self.max_pixels = max_pixels

        self.ocr_model_path = ocr_model_path
        self.llm_model_path = llm_model_path

        if not self.use_custom_llm:
            # Load the OCR vision encoder to compress CoT images.
            _stage_log(f"AutoModel.from_pretrained start: {ocr_model_path}")
            self.ocr_model = AutoModel.from_pretrained(
                ocr_model_path, trust_remote_code=True, torch_dtype=torch.bfloat16
            ).to(device)
            _stage_log("AutoModel.from_pretrained done")
        else:
            # Load a custom multimodal model (Qwen2.5-VL, Qwen3-VL, or Qwen3.5).
            # Detect model_type; a path such as Qwen3.5-2B need not contain "VL".
            try:
                _stage_log(f"AutoConfig.from_pretrained start: {llm_model_path}")
                cfg = AutoConfig.from_pretrained(llm_model_path, trust_remote_code=True)
                _stage_log("AutoConfig.from_pretrained done")
                model_type = getattr(cfg, "model_type", "")
            except Exception:
                _stage_log("AutoConfig.from_pretrained failed, fallback to model_type=''")
                model_type = ""

            if "Qwen2.5" in llm_model_path or model_type == "qwen2_5_vl":
                self.model_class = Qwen2_5_VLForConditionalGeneration
            elif model_type == "qwen3_5":
                self.model_class = Qwen3_5ForConditionalGeneration or AutoModelForImageTextToText
            else:
                self.model_class = Qwen3VLForConditionalGeneration
            self.model_type = model_type
            
            # Specify the device explicitly for multi-GPU training instead of device_map="auto".
            # This lets DeepSpeed manage device placement.
            _stage_log(f"{self.model_class.__name__}.from_pretrained start")
            self.mllm_model = self.model_class.from_pretrained(
                llm_model_path,
                trust_remote_code=True,
                dtype=torch.bfloat16,
                device_map=None,
            ).to(device)
            _stage_log(f"{self.model_class.__name__}.from_pretrained done")

            if model_type == "qwen3_5" and _env_flag("ROT_FORCE_QWEN35_TORCH_GDN", True):
                self._force_qwen35_torch_gated_delta_rule()

        # Freeze the vision encoder; only subsequent layers are trained.
        if freeze_vision:
            _stage_log("_freeze_vision_encoders start")
            self._freeze_vision_encoders()
            _stage_log("_freeze_vision_encoders done")

    def _ensure_processor(self):
        """Lazily initialize the multimodal processor once per rank.

        Keeping this centralized avoids repeated from_pretrained calls and lets
        training prewarm processor loading before the first forward pass.
        """
        if not hasattr(self, "processor"):
            from transformers import AutoProcessor

            self.processor = AutoProcessor.from_pretrained(
                self.llm_model_path, trust_remote_code=True
            )
        return self.processor

    def _resize_to_max_pixels(self, image: Image.Image) -> Image.Image:
        """Keep aspect ratio while constraining total pixels."""
        if self.max_pixels is None or self.max_pixels <= 0:
            return image
        width, height = image.size
        total_pixels = width * height
        if total_pixels <= self.max_pixels:
            return image
        scale = (self.max_pixels / float(total_pixels)) ** 0.5
        new_width = max(28, int(width * scale))
        new_height = max(28, int(height * scale))
        # Qwen-VL patching is friendlier when spatial dims stay divisible by 28.
        new_width = max(28, (new_width // 28) * 28)
        new_height = max(28, (new_height // 28) * 28)
        if new_width == width and new_height == height:
            return image
        return image.resize((new_width, new_height), Image.Resampling.LANCZOS)

    def _freeze_vision_encoders(self):
        """Freeze SAM, CLIP, and the projector.

        Rationale:
        1. Target vision embeddings are computed under torch.no_grad() and require no gradients.
        2. Distillation uses a frozen teacher (vision encoder) and a trainable student (projection head).
        3. Preserve pretrained weights and the OCR model's vision-language alignment.
        4. Keep the training targets stable and avoid target-distribution drift.
        """
        if not self.use_custom_llm:
            # The underlying vision model is stored in self.ocr_model.model.
            model = self.ocr_model.model if hasattr(self.ocr_model, "model") else self.ocr_model
            for param in model.sam_model.parameters():
                param.requires_grad = False
            for param in model.vision_model.parameters():
                param.requires_grad = False
            for param in model.projector.parameters():
                param.requires_grad = False
        else:
            model = self.get_vision_tower()
            for param in model.parameters():
                param.requires_grad = False

    def _force_qwen35_torch_gated_delta_rule(self) -> None:
        """Use the torch fallback for Qwen3.5 GDN to avoid FLA saved-tensor inplace issues."""
        if torch_chunk_gated_delta_rule is None:
            print("⚠️  ROT_FORCE_QWEN35_TORCH_GDN requested but torch fallback is unavailable.", flush=True)
            return

        patched = 0
        for module in self.mllm_model.modules():
            if module.__class__.__name__ == "Qwen3_5GatedDeltaNet" and hasattr(module, "chunk_gated_delta_rule"):
                module.chunk_gated_delta_rule = torch_chunk_gated_delta_rule
                patched += 1

        if patched:
            print(
                f"✓ Patched {patched} Qwen3.5 GatedDeltaNet layers to torch_chunk_gated_delta_rule "
                "(set ROT_FORCE_QWEN35_TORCH_GDN=0 to use FLA).",
                flush=True,
            )

    def get_vision_tower(self):
        """Return the vision tower: mllm_model.model.visual for Qwen3.5,
        or mllm_model.visual for Qwen2.5-VL and Qwen3-VL."""
        model = self._base_mllm()
        if hasattr(model, "visual"):
            return model.visual
        if hasattr(model, "model") and hasattr(model.model, "visual"):
            return model.model.visual
        raise AttributeError("Cannot find visual encoder in the model")

    def _base_mllm(self):
        """Unwrap PEFT to return the underlying *ForConditionalGeneration model."""
        m = self.mllm_model
        if hasattr(m, "get_base_model"):  # PeftModel
            return m.get_base_model()
        return m

    def get_mm_model(self):
        """Return the multimodal Qwen3_5Model core, including .visual, .language_model,
        get_image_features, and rope_deltas needed for continuation. Use this core
        when continuing latent/answer stages from a KV cache to preserve 3D M-RoPE positions."""
        base = self._base_mllm()
        if getattr(self, "model_type", "") == "qwen3_5":
            return base.model  # Qwen3_5Model
        # The Qwen2.5-VL and Qwen3-VL cores are also stored in .model.
        return base.model if hasattr(base, "model") else base

    def encode_image(self, image: Image.Image, image_size: int = 1024) -> torch.Tensor:
        """
        Encode an image as compressed vision embeddings using Qwen3-VL.

        Args:
            image: PIL Image
            image_size: Image size.

        Returns:
            vision_embeddings: [num_tokens, hidden_dim]
        """
        from qwen_vl_utils import process_vision_info

        # Process the image with the official Qwen3-VL processor.
        processor = self._ensure_processor()
        image = self._resize_to_max_pixels(image)
        # Qwen3-VL uses a specific message format for image inputs.
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": image,  # Pass the PIL Image directly.
                    },
                ],
            }
        ]
        # Process visual inputs with process_vision_info.
        # This follows the standard Qwen3-VL processing pipeline.
        # Qwen2.5-VL uses a similar initial processing pipeline.
        image_inputs, video_inputs = process_vision_info(messages)
        # Apply the chat template to obtain the text prompt.
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False  # Only vision features are needed.
        )
        # Convert the image to tensors with the processor.
        inputs = processor(
            text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt"
        )

        # Determine the device on which the model is actually placed.
        # For DeepSpeed wrappers, inspect the model parameters.
        model = self.mllm_model
        try:
            # Try to obtain the device from model parameters.
            if hasattr(model, "visual"):
                vision_tower = model.visual
            elif hasattr(model, "model") and hasattr(model.model, "visual"):
                vision_tower = model.model.visual
            else:
                raise AttributeError("Cannot find visual encoder in the model")

            # Inspect the device of the vision tower parameters.
            vision_device = next(vision_tower.parameters()).device
        except (StopIteration, AttributeError):
            # If unavailable, try the full model.
            try:
                vision_device = next(model.parameters()).device
            except (StopIteration, AttributeError):
                # Fall back to self.device as a last resort.
                if isinstance(self.device, str):
                    vision_device = torch.device(self.device)
                else:
                    vision_device = self.device

        # Move processed image data to the correct device and dtype.
        # The processor returns CPU tensors by default, so move them explicitly to the GPU.
        pixel_values = inputs["pixel_values"]
        # print(pixel_values.shape)
        if pixel_values.device.type != vision_device.type:
            pixel_values = pixel_values.to(vision_device)
        pixel_values = pixel_values.to(torch.bfloat16)

        image_grid_thw = inputs.get("image_grid_thw", None)
        if image_grid_thw is not None:
            if image_grid_thw.device.type != vision_device.type:
                image_grid_thw = image_grid_thw.to(vision_device)

        with torch.no_grad():  # Inference mode reduces GPU memory use.
            # For Qwen3.5, call the high-level get_image_features and take pooler_output.
            # This matches the teacher latents to image_embeds injected into the LLM sequence.
            if getattr(self, "model_type", "") == "qwen3_5":
                vision_output = self.get_mm_model().get_image_features(pixel_values, image_grid_thw)
                image_embeds = vision_output.pooler_output  # Tuple of [num_tokens, hidden] tensors, one per image.
                if isinstance(image_embeds, (list, tuple)):
                    vision_embeddings = torch.cat([e for e in image_embeds], dim=0)
                else:
                    vision_embeddings = image_embeds
                if vision_embeddings.device != vision_device:
                    vision_embeddings = vision_embeddings.to(vision_device)
                if vision_embeddings.dim() == 3:
                    vision_embeddings = vision_embeddings.squeeze(0)
                return vision_embeddings  # [num_tokens, hidden_dim]

            # Qwen3-VL vision encoding pipeline.
            # 1. Extract visual features through the vision tower (ViT).

            # Process image patches.
            # Qwen3-VL supports dynamic resolution by splitting images into patches.
            '''
            https://github.com/QwenLM/Qwen3-VL/blob/main/qwen-vl-finetune/qwenvl/train/train_qwen.py

            def forward(self, hidden_states: torch.Tensor, grid_thw: torch.Tensor, **kwargs) -> torch.Tensor:
                """
                Args:
                    hidden_states (`torch.Tensor` of shape `(seq_len, hidden_size)`):
                        The final hidden states of the model.
                    grid_thw (`torch.Tensor` of shape `(num_images_or_videos, 3)`):
                        The temporal, height and width of feature shape of each image in LLM.

                Returns:
                    `torch.Tensor`: hidden_states.
                """
                hidden_states = self.patch_embed(hidden_states)

                pos_embeds = self.fast_pos_embed_interpolate(grid_thw)
                hidden_states = hidden_states + pos_embeds

            '''
            vision_outputs = vision_tower(
                hidden_states=pixel_values,
                grid_thw=image_grid_thw,  # Supply visual-processing metadata.
            )

            # Retrieve visual features.
            # Qwen3-VL output shape: [batch_size, num_patches, hidden_dim].
            # The Qwen3-VL vision encoder returns a tuple.
            # vision_outputs[0] contains the hidden state.
            # vision_outputs[1] is a list of three deepstack features; see the model config for layers.
            # Use the hidden state here.
            if self.model_class == Qwen2_5_VLForConditionalGeneration:
                vision_embeddings = vision_outputs
            elif self.model_class == Qwen3VLForConditionalGeneration:
                vision_embeddings = (
                    vision_outputs.last_hidden_state if hasattr(vision_outputs, "last_hidden_state") else vision_outputs[0]
                )
            else: raise ValueError(f"Unsupported model class: {self.model_class}")
            # Ensure vision_embeddings are on the correct device.
            if vision_embeddings.device != vision_device:
                vision_embeddings = vision_embeddings.to(vision_device)

            # Remove the batch dimension (assuming batch_size = 1).
            if vision_embeddings.dim() == 3:
                vision_embeddings = vision_embeddings.squeeze(0)  # [num_patches, hidden_dim]

        return vision_embeddings  # [num_tokens, hidden_dim]

    def get_mllm_model(self):
        if self.use_custom_llm:
            return self.mllm_model

    def get_language_model(self):
        """Return the text-only language model for latent/answer continuation from a KV cache.
        Qwen3.5: mllm_model.model.language_model；Qwen2.5-VL/Qwen3-VL: mllm_model.language_model。"""
        if not self.use_custom_llm:
            return self.ocr_model
        model = self.mllm_model
        if getattr(self, "model_type", "") == "qwen3_5":
            return model.model.language_model
        if hasattr(model, "language_model"):
            return model.language_model
        if hasattr(model, "model") and hasattr(model.model, "language_model"):
            return model.model.language_model
        raise AttributeError("Cannot find language_model in the model")

    def build_document_prefix(self, image: Image.Image, instruction: str):
        """Build multimodal inputs from a document image and instructions for a prefix forward.

        Return all processor tensors (input_ids, attention_mask, pixel_values,
        image_grid_thw, mm_token_type_ids, etc.). Preserve mm_token_type_ids for Qwen3.5 M-RoPE.
        The caller is responsible for device and dtype conversion.
        """
        processor = self._ensure_processor()
        image = self._resize_to_max_pixels(image)
        messages = [
            {"role": "system", "content": [{"type": "text", "text": "You are a helpful assistant."}]},
            {"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": instruction},
            ]},
        ]
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = processor(text=[text], images=[image], padding=True, return_tensors="pt")
        return inputs

    def build_text_prefix(self, instruction: str):
        """Build a system/user text-only prefix for the latent-only answer loss."""
        processor = self._ensure_processor()
        messages = [
            {"role": "system", "content": [{"type": "text", "text": "You are a helpful assistant."}]},
            {"role": "user", "content": [{"type": "text", "text": instruction}]},
        ]
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return processor(text=[text], padding=True, return_tensors="pt")

    def get_tokenizer(self):
        """Return the tokenizer."""
        debug_init = os.environ.get("ROT_DEBUG_INIT", "").strip().lower() in {"1", "true", "yes", "y", "on"}
        debug_rank = os.environ.get("LOCAL_RANK", "0")
        if debug_init:
            print(f"[debug][rank{debug_rank}][ocr-init] AutoTokenizer.from_pretrained start", flush=True)
        if self.use_custom_llm:
            tokenizer = AutoTokenizer.from_pretrained(self.llm_model_path, trust_remote_code=True)
        else:
            tokenizer = AutoTokenizer.from_pretrained(self.ocr_model_path, trust_remote_code=True)
        if debug_init:
            print(f"[debug][rank{debug_rank}][ocr-init] AutoTokenizer.from_pretrained done", flush=True)
        return tokenizer

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Process a batch of images if needed.

        Args:
            images: [batch_size, 3, H, W]

        Returns:
            embeddings: List of [num_tokens, hidden_dim]
        """
        # Native batch processing is not supported; encode images individually.
        raise NotImplementedError("Batch processing not yet implemented, use encode_image() for single images")


if __name__ == "__main__":
    # Test example.
    encoder = OCRVisionEncoder()

    # Create a test image.
    test_image = Image.new("RGB", (1024, 1024), color="white")

    # Encode the image.
    embeddings = encoder.encode_image(test_image)
