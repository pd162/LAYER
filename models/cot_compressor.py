# Supplementary release: extracted/adapted from the supplied source snapshot.
# Packaging changes are documented in docs/CHANGES.md; see THIRD_PARTY_NOTICES.md.
"""
CoT compressor
Render CoT to image
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss
import math
from typing import Optional, Tuple, Dict, Any, List, Union
from PIL import Image
from transformers import DynamicCache

from .text_to_image import LayoutToImageRenderer, TextToImageRenderer
from .ocr_wrapper import OCRVisionEncoder
from .loss import StableLossFunctions
from scripts.ocr_grounded_kie import (
    build_faithfulness_token_weights,
    build_field_block_alignment_targets,
    choose_adaptive_rot_route,
)


class SwiGLU(nn.Module):
    """
    SwiGLU
    """
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.w1 = nn.Linear(input_dim, hidden_dim, bias=False)  # gate projection
        self.w2 = nn.Linear(input_dim, hidden_dim, bias=False)  # value projection
        self.w3 = nn.Linear(hidden_dim, input_dim, bias=False)  # output projection

    def forward(self, x):
        # x: (..., input_dim)
        gate = F.silu(self.w1(x))      # (..., hidden_dim)
        value = self.w2(x)              # (..., hidden_dim)
        hidden = gate * value           # element-wise product
        return self.w3(hidden)          # (..., input_dim)


class SimpleBBoxEncoder(nn.Module):
    """Encode normalized bbox coordinates into the model hidden space."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, bbox_tensor: torch.Tensor) -> torch.Tensor:
        return self.net(bbox_tensor)


class CoTCompressor(nn.Module):
    """
    CoTCompressor
    """

    def __init__(
        self,
        ocr_model_path: str = "path/to/xxx",
        llm_model_path: str = "path/to/xxx",
        image_size: int = 512,
        font_size: int = 16,
        device: str = "cuda",
        freeze_vision: bool = True,
        use_projection_head: bool = True,
        projection_hidden_dim: int = 2048,
        enable_lora: bool = True,
        use_lora: Optional[bool] = None,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        lora_target_modules: Optional[List[str]] = None,
        use_uncertainty_weighting: bool = True,
        vision_loss_weight: float = 1.0,
        lm_loss_weight: float = 1.0,
        use_custom_llm: bool = True,
        loss_type: str = "mse_only",
        # Stage II
        stage2_mode: bool = False,
        train_lm_head_only: bool = False,
        freeze_projection_head: bool = False,
        include_img_end_loss: bool = False,
        include_vision_loss: bool = True,
        latent_only_lm_loss_prob: float = 0.0,
        max_vision_tokens: int = 256,
        max_answer_tokens: int = 512,
        use_faithfulness_loss: bool = False,
        faithfulness_loss_weight: float = 0.0,
        faithfulness_token_boost: float = 1.0,
        faithfulness_min_match_score: float = 0.0,
        faithfulness_min_ocr_confidence: float = 0.0,
        faithfulness_unique_match_only: bool = False,
        faithfulness_max_token_weight: float = 2.5,
        use_adaptive_routing: bool = False,
        adaptive_fast_tokens: int = 32,
        adaptive_short_tokens: int = 96,
        adaptive_full_tokens: Optional[int] = None,
        adaptive_fast_threshold: float = 0.75,
        adaptive_short_threshold: float = 1.55,
        adaptive_force_full_prob: float = 0.0,
        adaptive_disable_fast_route: bool = False,
        use_field_block_alignment: bool = False,
        alignment_loss_weight: float = 0.0,
        alignment_min_match_score: float = 0.9,
        alignment_min_ocr_confidence: float = 0.9,
        alignment_unique_match_only: bool = True,
        alignment_skip_ambiguous_spans: bool = True,
        alignment_max_examples_per_sample: int = 8,
        alignment_temperature: float = 0.07,
        use_copy_aux_loss: bool = False,
        copy_aux_loss_weight: float = 0.0,
        copy_aux_min_match_score: float = 0.9,
        copy_aux_min_ocr_confidence: float = 0.9,
        copy_aux_unique_match_only: bool = True,
        copy_aux_skip_ambiguous_spans: bool = True,
        copy_aux_max_examples_per_sample: int = 8,
        copy_aux_temperature: float = 0.07,
        use_visual_layout_teacher: bool = False,
        visual_layout_teacher_max_blocks: int = 128,
        visual_layout_teacher_show_block_index: bool = False,
        visual_layout_teacher_render_mode: str = "square",
    ):
        super().__init__()

        self.device = device
        self.image_size = image_size
        self.use_projection_head = use_projection_head
        self.use_uncertainty_weighting = use_uncertainty_weighting
        self.vision_loss_weight = vision_loss_weight
        self.lm_loss_weight = lm_loss_weight
        
        # Stage II config
        self.stage2_mode = stage2_mode
        self.train_lm_head_only = train_lm_head_only
        self.freeze_projection_head = freeze_projection_head
        self.include_img_end_loss = include_img_end_loss
        self.include_vision_loss = include_vision_loss
        self.latent_only_lm_loss_prob = max(0.0, min(1.0, float(latent_only_lm_loss_prob)))
        self.max_vision_tokens = max_vision_tokens
        self.max_answer_tokens = max_answer_tokens
        self.use_faithfulness_loss = use_faithfulness_loss
        self.faithfulness_loss_weight = float(faithfulness_loss_weight)
        self.faithfulness_token_boost = float(faithfulness_token_boost)
        self.faithfulness_min_match_score = float(faithfulness_min_match_score)
        self.faithfulness_min_ocr_confidence = float(faithfulness_min_ocr_confidence)
        self.faithfulness_unique_match_only = bool(faithfulness_unique_match_only)
        self.faithfulness_max_token_weight = float(faithfulness_max_token_weight)
        self.use_adaptive_routing = bool(use_adaptive_routing)
        self.adaptive_fast_tokens = max(1, int(adaptive_fast_tokens))
        self.adaptive_short_tokens = max(1, int(adaptive_short_tokens))
        adaptive_full_tokens = self.max_vision_tokens if adaptive_full_tokens is None else adaptive_full_tokens
        self.adaptive_full_tokens = max(1, int(adaptive_full_tokens))
        self.adaptive_fast_threshold = float(adaptive_fast_threshold)
        self.adaptive_short_threshold = float(adaptive_short_threshold)
        self.adaptive_force_full_prob = max(0.0, min(1.0, float(adaptive_force_full_prob)))
        self.adaptive_disable_fast_route = bool(adaptive_disable_fast_route)
        self.use_field_block_alignment = bool(use_field_block_alignment)
        self.alignment_loss_weight = float(alignment_loss_weight)
        self.alignment_min_match_score = float(alignment_min_match_score)
        self.alignment_min_ocr_confidence = float(alignment_min_ocr_confidence)
        self.alignment_unique_match_only = bool(alignment_unique_match_only)
        self.alignment_skip_ambiguous_spans = bool(alignment_skip_ambiguous_spans)
        self.alignment_max_examples_per_sample = max(1, int(alignment_max_examples_per_sample))
        self.alignment_temperature = max(1e-4, float(alignment_temperature))
        self.use_copy_aux_loss = bool(use_copy_aux_loss)
        self.copy_aux_loss_weight = float(copy_aux_loss_weight)
        self.copy_aux_min_match_score = float(copy_aux_min_match_score)
        self.copy_aux_min_ocr_confidence = float(copy_aux_min_ocr_confidence)
        self.copy_aux_unique_match_only = bool(copy_aux_unique_match_only)
        self.copy_aux_skip_ambiguous_spans = bool(copy_aux_skip_ambiguous_spans)
        self.copy_aux_max_examples_per_sample = max(1, int(copy_aux_max_examples_per_sample))
        self.copy_aux_temperature = max(1e-4, float(copy_aux_temperature))
        self.use_visual_layout_teacher = bool(use_visual_layout_teacher)
        self.visual_layout_teacher_max_blocks = max(1, int(visual_layout_teacher_max_blocks))
        self.visual_layout_teacher_show_block_index = bool(visual_layout_teacher_show_block_index)
        self.visual_layout_teacher_render_mode = str(visual_layout_teacher_render_mode or "square")
        # This training-log marker identifies the two-pass KIE implementation without teacher forcing.
        # Loss values alone may not reveal an accidentally loaded older checkpoint or code version.
        self.forward_impl = "kie_two_pass_parallel_query_trainable_special_mse_cosine_v3"
        self.forward_impl_file = __file__
        
        # Loss type
        self.loss_type = loss_type
        self.loss_functions = StableLossFunctions(self.loss_type)

        # Text Renderer
        self.text_renderer = TextToImageRenderer(
            image_size=image_size,
            font_size=font_size,
        )
        self.layout_renderer = LayoutToImageRenderer(
            image_size=image_size,
            font_size=font_size,
            max_blocks=self.visual_layout_teacher_max_blocks,
            show_block_index=self.visual_layout_teacher_show_block_index,
        )

        # Vision Encoder
        self.vision_encoder = OCRVisionEncoder(
            ocr_model_path=ocr_model_path,
            llm_model_path=llm_model_path,
            device=device,
            freeze_vision=freeze_vision,
            use_custom_llm=use_custom_llm,
        )

        self.llm_loss_function = self.vision_encoder.mllm_model.loss_function
        self.llm_lm_head = self.vision_encoder.mllm_model.lm_head

        # tokenizer & language_model
        self.tokenizer = self.vision_encoder.get_tokenizer()
        self.language_model = self.vision_encoder.get_language_model()

        # hidden dimension
        self.hidden_dim = self.language_model.config.get_text_config().hidden_size
        self.alignment_text_projection = nn.Sequential(
            nn.LayerNorm(self.hidden_dim, eps=1e-6),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        ).to(dtype=self.language_model.dtype)
        self.alignment_bbox_encoder = SimpleBBoxEncoder(self.hidden_dim).to(dtype=self.language_model.dtype)
        self.alignment_query_projection = nn.Sequential(
            nn.LayerNorm(self.hidden_dim, eps=1e-6),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        ).to(dtype=self.language_model.dtype)

        # projection head
        if use_projection_head:
            self.projection_head = nn.Sequential(
                nn.LayerNorm(self.hidden_dim, eps=1e-6),
                nn.Linear(self.hidden_dim, projection_hidden_dim),
                SwiGLU(input_dim=projection_hidden_dim, hidden_dim=projection_hidden_dim),
                nn.Linear(projection_hidden_dim, self.hidden_dim),
            )
            self.projection_head = self.projection_head.to(dtype=self.language_model.dtype)
        else:
            self.projection_head = None
        
        if use_uncertainty_weighting:
            self.log_var_vision = nn.Parameter(torch.zeros(1), requires_grad=True)  # log(σ_vision²)
            self.log_var_lm = nn.Parameter(torch.zeros(1), requires_grad=True)      # log(σ_lm²)
        
        # <img_begin> <img_end> token
        new_tokens = []
        if "<img_begin>" not in self.tokenizer.vocab:
            new_tokens.append("<img_begin>")
        if "<img>" not in self.tokenizer.vocab:
            new_tokens.append("<img>")
        if "<img_end>" not in self.tokenizer.vocab:
            new_tokens.append("<img_end>")
        
        if new_tokens:
            self.tokenizer.add_tokens(new_tokens)
            if self.language_model:
                self.language_model.resize_token_embeddings(len(self.tokenizer))
                self.llm_lm_head = self.vision_encoder.mllm_model.lm_head
        
        self.img_begin_token_id = self.tokenizer.vocab["<img_begin>"]
        self.img_token_id = self.tokenizer.vocab["<img>"] 
        self.img_end_token_id = self.tokenizer.vocab["<img_end>"]
        
        self._init_special_token_embeddings()
        self._init_trainable_special_token_parameters()

    def _compute_alignment_loss(
        self,
        *,
        answer_text: str,
        answer_ids: torch.Tensor,
        answer_hidden: torch.Tensor,
        sample_meta: Optional[Dict[str, Any]],
        embed_tokens: nn.Module,
        model_device: torch.device,
        model_dtype: torch.dtype,
    ) -> Optional[torch.Tensor]:
        if not self.use_field_block_alignment or self.alignment_loss_weight <= 0:
            return None

        targets = build_field_block_alignment_targets(
            answer_text,
            sample_meta,
            min_match_score=self.alignment_min_match_score,
            min_ocr_confidence=self.alignment_min_ocr_confidence,
            unique_match_only=self.alignment_unique_match_only,
            skip_ambiguous_spans=self.alignment_skip_ambiguous_spans,
            max_examples=self.alignment_max_examples_per_sample,
        )
        if not targets:
            return None

        grounded = ((sample_meta or {}).get("grounded_kie") or sample_meta or {})
        ocr_blocks = grounded.get("ocr_blocks") or []
        if not ocr_blocks:
            return None
        block_by_order = {
            int(block.get("reading_order", idx)): block
            for idx, block in enumerate(ocr_blocks)
        }

        tokenized = self.tokenizer(
            answer_text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        offsets = tokenized.get("offset_mapping")
        if offsets is None:
            return None

        token_hidden = answer_hidden[0]  # [seq, H]
        block_cache: Dict[int, torch.Tensor] = {}
        losses: List[torch.Tensor] = []

        def _block_repr(block: Dict[str, Any]) -> Optional[torch.Tensor]:
            reading_order = int(block.get("reading_order", -1))
            cached = block_cache.get(reading_order)
            if cached is not None:
                return cached

            text = str(block.get("text", "") or "").strip()
            if not text:
                return None
            block_ids = self.tokenizer(
                [text],
                return_tensors="pt",
                add_special_tokens=False,
                truncation=True,
                max_length=64,
            ).to(model_device)["input_ids"]
            if block_ids.numel() == 0:
                return None
            block_embeds = embed_tokens(block_ids).to(model_dtype)
            text_repr = block_embeds.mean(dim=1)  # [1, H]
            bbox = block.get("bbox_norm") or block.get("bbox") or [0.0, 0.0, 0.0, 0.0]
            bbox_tensor = torch.tensor(
                [[float(v) for v in bbox[:4]]],
                device=model_device,
                dtype=model_dtype,
            )
            bbox_repr = self.alignment_bbox_encoder(bbox_tensor)
            combined = self.alignment_text_projection(text_repr) + bbox_repr
            combined = F.normalize(combined.float(), dim=-1).to(model_dtype)
            block_cache[reading_order] = combined
            return combined

        all_block_reprs: List[torch.Tensor] = []
        all_orders: List[int] = []
        for order, block in sorted(block_by_order.items()):
            rep = _block_repr(block)
            if rep is None:
                continue
            all_block_reprs.append(rep)
            all_orders.append(order)
        if len(all_block_reprs) < 2:
            return None
        all_block_tensor = torch.cat(all_block_reprs, dim=0).float()  # [B, H]

        for target in targets:
            token_indices = [
                idx
                for idx, (start, end) in enumerate(offsets)
                if min(end, target["span_end"]) - max(start, target["span_start"]) > 0
            ]
            if not token_indices:
                continue
            query_hidden = token_hidden[token_indices].mean(dim=0, keepdim=True).to(model_dtype)
            query_repr = self.alignment_query_projection(query_hidden)
            query_repr = F.normalize(query_repr.float(), dim=-1)

            try:
                positive_index = all_orders.index(int(target["positive_reading_order"]))
            except ValueError:
                continue

            logits = torch.matmul(query_repr, all_block_tensor.transpose(0, 1)) / self.alignment_temperature
            labels = torch.tensor([positive_index], device=model_device, dtype=torch.long)
            losses.append(F.cross_entropy(logits, labels))

        if not losses:
            return None
        return torch.stack(losses).mean()

    def _compute_copy_aux_loss(
        self,
        *,
        answer_text: str,
        answer_ids: torch.Tensor,
        answer_hidden: torch.Tensor,
        sample_meta: Optional[Dict[str, Any]],
        embed_tokens: nn.Module,
        model_device: torch.device,
        model_dtype: torch.dtype,
    ) -> Optional[torch.Tensor]:
        """Contrast answer value spans against their OCR evidence blocks.

        This is a copy-oriented auxiliary objective: answer spans that can be
        automatically matched to OCR blocks are pulled toward the corresponding
        block representation and pushed away from other OCR blocks in the page.
        """
        if not self.use_copy_aux_loss or self.copy_aux_loss_weight <= 0:
            return None

        targets = build_field_block_alignment_targets(
            answer_text,
            sample_meta,
            min_match_score=self.copy_aux_min_match_score,
            min_ocr_confidence=self.copy_aux_min_ocr_confidence,
            unique_match_only=self.copy_aux_unique_match_only,
            skip_ambiguous_spans=self.copy_aux_skip_ambiguous_spans,
            max_examples=self.copy_aux_max_examples_per_sample,
        )
        if not targets:
            return None

        grounded = ((sample_meta or {}).get("grounded_kie") or sample_meta or {})
        ocr_blocks = grounded.get("ocr_blocks") or []
        if not ocr_blocks:
            return None

        block_by_order = {
            int(block.get("reading_order", idx)): block
            for idx, block in enumerate(ocr_blocks)
        }
        tokenized = self.tokenizer(
            answer_text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        offsets = tokenized.get("offset_mapping")
        if offsets is None:
            return None

        block_reprs: List[torch.Tensor] = []
        block_orders: List[int] = []
        for order, block in sorted(block_by_order.items()):
            text = str(block.get("text", "") or "").strip()
            if not text:
                continue
            block_ids = self.tokenizer(
                [text],
                return_tensors="pt",
                add_special_tokens=False,
                truncation=True,
                max_length=64,
            ).to(model_device)["input_ids"]
            if block_ids.numel() == 0:
                continue
            block_embeds = embed_tokens(block_ids).to(model_dtype)
            text_repr = block_embeds.mean(dim=1)
            bbox = block.get("bbox_norm") or block.get("bbox") or [0.0, 0.0, 0.0, 0.0]
            bbox_tensor = torch.tensor(
                [[float(v) for v in bbox[:4]]],
                device=model_device,
                dtype=model_dtype,
            )
            bbox_repr = self.alignment_bbox_encoder(bbox_tensor)
            block_repr = self.alignment_text_projection(text_repr) + bbox_repr
            block_reprs.append(F.normalize(block_repr.float(), dim=-1))
            block_orders.append(order)

        if len(block_reprs) < 2:
            return None
        block_tensor = torch.cat(block_reprs, dim=0)  # [num_blocks, H]
        token_hidden = answer_hidden[0]
        losses: List[torch.Tensor] = []
        for target in targets:
            token_indices = [
                idx
                for idx, (start, end) in enumerate(offsets)
                if min(end, target["span_end"]) - max(start, target["span_start"]) > 0
            ]
            if not token_indices:
                continue
            try:
                positive_index = block_orders.index(int(target["positive_reading_order"]))
            except ValueError:
                continue
            answer_repr = token_hidden[token_indices].mean(dim=0, keepdim=True).to(model_dtype)
            answer_repr = self.alignment_query_projection(answer_repr)
            answer_repr = F.normalize(answer_repr.float(), dim=-1)
            logits = torch.matmul(answer_repr, block_tensor.transpose(0, 1)) / self.copy_aux_temperature
            labels = torch.tensor([positive_index], device=model_device, dtype=torch.long)
            losses.append(F.cross_entropy(logits, labels))

        if not losses:
            return None
        return torch.stack(losses).mean()
    
    def _init_special_token_embeddings(self):
        """
        """
        target_norm_scale = 1.0

        model_dtype = self.language_model.dtype
        try:
            model_device = next(self.language_model.parameters()).device
        except:
            model_device = torch.device(self.device) if isinstance(self.device, str) else self.device
        
        embed_table = self.language_model.get_input_embeddings()
        
        # 1. <img_begin>
        with torch.no_grad():
            v_begin = torch.randn(self.hidden_dim, dtype=model_dtype, device=model_device)
            v_begin = v_begin / (v_begin.norm() + 1e-6)
            v_begin = v_begin * (target_norm_scale * math.sqrt(self.hidden_dim))
            embed_table.weight[self.img_begin_token_id] = v_begin
        
        # 2. <img>
        with torch.no_grad():
            v_img = torch.randn(self.hidden_dim, dtype=model_dtype, device=model_device)
            v_img = v_img / (v_img.norm() + 1e-6)
            v_img = v_img * (target_norm_scale * math.sqrt(self.hidden_dim))
            embed_table.weight[self.img_token_id] = v_img
        
        # 3. <img_end>
        with torch.no_grad():
            v_end = torch.randn(self.hidden_dim, dtype=model_dtype, device=model_device)
            v_end = v_end / (v_end.norm() + 1e-6)
            v_end = v_end * (target_norm_scale * math.sqrt(self.hidden_dim))
            embed_table.weight[self.img_end_token_id] = v_end

    def _init_trainable_special_token_parameters(self):
        """Make the three latent control tokens independently trainable parameters.

        The language model is frozen in Stage 1, so directly looking up <img>, <img_begin>,
        and <img_end> would prevent their embeddings from learning. Initialize independent
        nn.Parameters and use them in forward/generate without unfreezing the vocabulary table.
        """
        embed_table = self.language_model.get_input_embeddings()
        self.img_begin_embed_param = nn.Parameter(
            embed_table.weight[self.img_begin_token_id].detach().clone()
        )
        self.img_token_embed_param = nn.Parameter(
            embed_table.weight[self.img_token_id].detach().clone()
        )
        self.img_end_embed_param = nn.Parameter(
            embed_table.weight[self.img_end_token_id].detach().clone()
        )

    def _special_token_embeds(self, name: str, batch_size: int, seq_len: int, device, dtype):
        param = getattr(self, f"{name}_embed_param", None)
        if param is None:
            token_id_attr = "img_token_id" if name == "img_token" else f"{name}_token_id"
            token_id = getattr(self, token_id_attr)
            ids = torch.full((batch_size, seq_len), token_id, dtype=torch.long, device=device)
            return self.language_model.get_input_embeddings()(ids)
        return param.to(device=device, dtype=dtype).view(1, 1, -1).expand(batch_size, seq_len, -1)
    
    def compress_cot(self, cot_text: str, return_image: bool = False) -> Tuple[torch.Tensor, Optional[Image.Image]]:
        """
        compress cot
        """
        image = self.text_renderer.render(cot_text)

        compressed = self.vision_encoder.encode_image(image, self.image_size)
        if return_image:
            return compressed, image
        return compressed, None

    def compress_layout_meta(
        self,
        sample_meta: Optional[Dict[str, Any]],
        original_size: Optional[Tuple[int, int]] = None,
        return_image: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Image.Image]]:
        """Render OCR blocks into a layout image and encode it as teacher target.

        This path is default-off and only activated by explicit config. It keeps
        the existing text-render teacher fully intact unless enabled.
        """
        meta = sample_meta or {}
        grounded = (meta.get("grounded_kie") or meta) if isinstance(meta, dict) else {}
        ocr_blocks = grounded.get("ocr_blocks") or []
        if not ocr_blocks:
            return self.compress_cot("", return_image=return_image)

        if self.visual_layout_teacher_render_mode == "aspect_long_side" and original_size:
            image = self.layout_renderer.render_blocks_aspect(
                ocr_blocks,
                original_size=original_size,
                long_side=self.image_size,
            )
        elif self.visual_layout_teacher_render_mode == "aspect_long_side_numeric" and original_size:
            image = self.layout_renderer.render_blocks_aspect_numeric(
                ocr_blocks,
                original_size=original_size,
                long_side=self.image_size,
            )
        elif self.visual_layout_teacher_render_mode == "aspect_long_side_adaptive_font" and original_size:
            image = self.layout_renderer.render_blocks_aspect_adaptive_font(
                ocr_blocks,
                original_size=original_size,
                long_side=self.image_size,
            )
        elif self.visual_layout_teacher_render_mode in {"normal_text", "square_full_text"}:
            image = self.layout_renderer.render_blocks_full_text(ocr_blocks, image_size=self.image_size)
        elif self.visual_layout_teacher_render_mode == "numeric":
            image = self.layout_renderer.render_blocks_numeric(ocr_blocks, image_size=self.image_size)
        else:
            image = self.layout_renderer.render_blocks(ocr_blocks, image_size=self.image_size)
        compressed = self.vision_encoder.encode_image(image, self.image_size)
        if return_image:
            return compressed, image
        return compressed, None

    def forward(
        self,
        question_texts,  # Union[str, List[str]]
        cot_texts,  # Union[str, List[str]]: Full OCR text supplies the KIE teacher targets.
        answer_texts=None,  # Optional[Union[str, List[str]]]: Key-value JSON for KIE.
        images=None,  # Optional[List[image path or PIL]]: Document images supplied to the student.
        sample_metas=None,  # Optional[List[dict]] —— OCR-grounded metadata for optional losses/routing
        return_loss: bool = True,
    ) -> Dict[str, Any]:
        """Multimodal KIE forward pass (route A).

        Sequence: [document image + instruction prefix] [<img_begin>] [predicted OCR visual latents] [<img_end>] [answer].
        - Teacher: Render full OCR text, then call encode_image to obtain target_vision_embeds.
        - Student: Run the multimodal prefix to obtain a KV cache, then predict latents with
            projection_head. Compute vision_loss against targets; continue from the cache for lm_loss.
        Continuation uses mm_model (Qwen3_5Model) with the prefix rope_deltas for 3D M-RoPE.
        """
        if isinstance(question_texts, str):
            question_texts = [question_texts]
            cot_texts = [cot_texts]
            if answer_texts is not None:
                answer_texts = [answer_texts]
            if images is not None and not isinstance(images, (list, tuple)):
                images = [images]
            if sample_metas is not None and not isinstance(sample_metas, (list, tuple)):
                sample_metas = [sample_metas]
        if images is None:
            raise ValueError("KIE forward requires images (document image paths or PIL images).")
        if sample_metas is None:
            sample_metas = [None] * len(question_texts)

        batch_size = len(question_texts)
        debug_first_batch = os.environ.get("ROT_DEBUG_FIRST_BATCH", "").strip().lower() in {"1", "true", "yes", "y", "on"}
        debug_rank = os.environ.get("LOCAL_RANK", "0")

        def _stage_log(message: str):
            if debug_first_batch:
                print(f"[debug][rank{debug_rank}][forward] {message}", flush=True)

        try:
            model_device = next(self.language_model.parameters()).device
        except Exception:
            model_device = torch.device(self.device) if isinstance(self.device, str) else self.device

        model_dtype = self.language_model.dtype
        mm_model = self.vision_encoder.get_mm_model()  # Qwen3_5Model
        embed_tokens = self.language_model.get_input_embeddings()

        def _load_image(img):
            if isinstance(img, Image.Image):
                return img.convert("RGB")
            return Image.open(img).convert("RGB")

        # 1) Teacher: Render the full OCR text and extract target vision embeddings.
        # Stage 2 and lm_loss-only training skip teacher targets to avoid extra noise and cost.
        need_vision_target = bool(self.include_vision_loss and self.vision_loss_weight != 0)
        target_vision_embeds_list = []
        num_vision_tokens_list = []
        _stage_log(f"forward start: batch_size={batch_size}, need_vision_target={need_vision_target}")
        for sample_idx, cot_text in enumerate(cot_texts):
            if need_vision_target:
                with torch.no_grad():
                    _stage_log("teacher compress_cot start")
                    sample_meta = sample_metas[sample_idx] if sample_idx < len(sample_metas) else None
                    if self.use_visual_layout_teacher:
                        original_size = None
                        if self.visual_layout_teacher_render_mode in {
                            "aspect_long_side",
                            "aspect_long_side_numeric",
                            "aspect_long_side_adaptive_font",
                        }:
                            try:
                                original_image = _load_image(images[sample_idx])
                                original_size = original_image.size
                            except Exception:
                                original_size = None
                        target_vision_emb, _ = self.compress_layout_meta(
                            sample_meta,
                            original_size=original_size,
                        )
                    else:
                        target_vision_emb, _ = self.compress_cot(cot_text)
                    _stage_log("teacher compress_cot done")
                    if target_vision_emb.dim() == 2:
                        target_vision_emb = target_vision_emb.unsqueeze(0)
                    # Long OCR documents can produce widely varying patch counts, destabilizing loss, memory, and speed.
                    # Truncate consistently to max_vision_tokens during training and inference.
                    if self.max_vision_tokens and target_vision_emb.shape[1] > self.max_vision_tokens:
                        target_vision_emb = target_vision_emb[:, : self.max_vision_tokens, :]
                    target_vision_embeds_list.append(target_vision_emb.detach().clone())
                    num_vision_tokens_list.append(target_vision_emb.shape[1])
            else:
                target_vision_embeds_list.append(None)
                num_vision_tokens_list.append(self.max_vision_tokens)

        # 2-4) Predict latents in a single parallel forward pass, without autoregressive teacher forcing.
        # Feeding targets back as inputs can make projection_head learn an identity shortcut. Instead:
        #   Pass 1: Forward [document image + instruction prefix][<img_begin>][<img> x T][<img_end>].
        #           Project hidden states at the T query positions to predicted_latent for vision_loss.
        #   Pass 2 (when answers are available): Continue with the answer after replacing latent inputs
        #           with predicted_latent, preserving gradients to projection_head and the LLM input distribution.
        # RoPE gives the T identical <img> queries distinct hidden states at different positions.
        # Each latent prediction uses the prefix image/instruction context and latent-segment self-attention.
        all_vision_losses = []
        all_lm_losses = []
        all_faithfulness_losses = []
        all_alignment_losses = []
        all_copy_aux_losses = []
        routing_stats: List[Dict[str, Any]] = []
        for sample_idx in range(batch_size):
            _stage_log(f"sample {sample_idx}: load image start")
            question_text = question_texts[sample_idx]
            target_vision_embeds = target_vision_embeds_list[sample_idx]  # Optional[[1, T, H]]
            num_vision_tokens = num_vision_tokens_list[sample_idx]
            sample_meta = sample_metas[sample_idx] if sample_idx < len(sample_metas) else None
            if self.use_adaptive_routing:
                route_info = choose_adaptive_rot_route(
                    sample_meta,
                    default_tokens=num_vision_tokens,
                    fast_tokens=min(self.adaptive_fast_tokens, max(1, self.max_vision_tokens)),
                    short_tokens=min(self.adaptive_short_tokens, max(1, self.max_vision_tokens)),
                    full_tokens=min(self.adaptive_full_tokens, max(1, self.max_vision_tokens)),
                    fast_threshold=self.adaptive_fast_threshold,
                    short_threshold=self.adaptive_short_threshold,
                    disable_fast_route=self.adaptive_disable_fast_route,
                )
                if self.training and self.adaptive_force_full_prob > 0:
                    if torch.rand((), device=model_device).item() < self.adaptive_force_full_prob:
                        route_info = {
                            "route": "forced_full",
                            "vision_tokens": min(self.adaptive_full_tokens, max(1, self.max_vision_tokens)),
                            "complexity_score": route_info.get("complexity_score"),
                        }
                if route_info.get("route") != "default":
                    num_vision_tokens = max(1, int(route_info["vision_tokens"]))
            else:
                route_info = {"route": "disabled", "vision_tokens": int(num_vision_tokens), "complexity_score": None}
            if target_vision_embeds is not None:
                target_token_count = int(target_vision_embeds.shape[1])
                if num_vision_tokens > target_token_count:
                    route_info = {
                        **route_info,
                        "requested_vision_tokens": int(num_vision_tokens),
                        "vision_tokens": target_token_count,
                        "route": f"{route_info.get('route', 'adaptive')}_clamped",
                    }
                    num_vision_tokens = target_token_count
                if target_token_count != num_vision_tokens:
                    target_vision_embeds = target_vision_embeds[:, :num_vision_tokens, :].contiguous()
            routing_stats.append(route_info)
            image = _load_image(images[sample_idx])
            _stage_log(f"sample {sample_idx}: image loaded, num_vision_tokens={num_vision_tokens}")

            # ---- Prefix: Document image + instructions; collect the KV cache and rope_deltas. ----
            _stage_log(f"sample {sample_idx}: build_document_prefix start")
            prefix_inputs = self.vision_encoder.build_document_prefix(image, question_text)
            _stage_log(f"sample {sample_idx}: build_document_prefix done")
            prefix_inputs = {
                k: (v.to(model_device) if hasattr(v, "to") else v)
                for k, v in prefix_inputs.items()
            }
            if "pixel_values" in prefix_inputs:
                prefix_inputs["pixel_values"] = prefix_inputs["pixel_values"].to(model_dtype)

            _stage_log(f"sample {sample_idx}: prefix mm_model forward start")
            prefix_out = mm_model(
                input_ids=prefix_inputs["input_ids"],
                attention_mask=prefix_inputs.get("attention_mask"),
                pixel_values=prefix_inputs.get("pixel_values"),
                image_grid_thw=prefix_inputs.get("image_grid_thw"),
                mm_token_type_ids=prefix_inputs.get("mm_token_type_ids"),
                use_cache=True,
            )
            _stage_log(f"sample {sample_idx}: prefix mm_model forward done")
            prefix_kv = prefix_out.past_key_values
            prefix_len = prefix_kv.get_seq_length()  # Crop to this length between passes to isolate their cache updates.

            # ---- Pass 1: Use <img> query placeholders for the vision_loss segment. ----
            img_begin_ids = torch.full((1, 1), self.img_begin_token_id, dtype=torch.long, device=model_device)
            img_end_ids = torch.full((1, 1), self.img_end_token_id, dtype=torch.long, device=model_device)
            img_begin_embeds = self._special_token_embeds(
                "img_begin", 1, 1, model_device, model_dtype
            )                                                           # [1,1,H]
            img_end_embeds = self._special_token_embeds(
                "img_end", 1, 1, model_device, model_dtype
            )                                                           # [1,1,H]
            img_query_embeds = self._special_token_embeds(
                "img_token", 1, num_vision_tokens, model_device, model_dtype
            )                                                           # [1,T,H]

            vision_in_embeds = torch.cat(
                [img_begin_embeds, img_query_embeds, img_end_embeds], dim=1
            )  # [1, 1+T+1, H]

            # Pass 1 uses use_cache=True, then crops prefix_kv back to prefix_len.
            # This removes vision-segment KV entries appended in place before pass 2.
            _stage_log(f"sample {sample_idx}: latent pass-1 start")
            v_out = mm_model(
                inputs_embeds=vision_in_embeds,
                past_key_values=prefix_kv,
                use_cache=True,
                output_hidden_states=False,
            )
            _stage_log(f"sample {sample_idx}: latent pass-1 done")
            v_hidden = v_out.last_hidden_state  # [1, 1+T+1, H]
            prefix_kv.crop(prefix_len)  # Restore the prefix-only cache for pass 2.

            predicted_latent = None
            if self.projection_head is not None:
                # In pass 2, the T latent positions immediately follow <img_begin>.
                # Pass 1 must therefore select the T <img> query positions (1..T), excluding <img_begin>.
                # Selecting positions 0..T-1 shifts every latent by one position and can destabilize the loss.
                vision_in_hidden = v_hidden[:, 1 : 1 + num_vision_tokens, :]
                predicted_latent = self.projection_head(vision_in_hidden)  # [1,T,H]
                if need_vision_target and target_vision_embeds is not None:
                    v_loss = self.loss_functions.compute_vision_loss(
                        predicted_latent, target_vision_embeds
                    )
                    all_vision_losses.append(v_loss)
            del v_out, v_hidden

            # ---- Pass 2: Use predicted_latent inputs so lm_loss gradients reach projection_head. ----
            if answer_texts is not None and return_loss and predicted_latent is not None and self.lm_loss_weight != 0:
                lm_prefix_kv = prefix_kv
                text_prefix_out = None
                if self.stage2_mode and self.latent_only_lm_loss_prob > 0:
                    if torch.rand((), device=model_device).item() < self.latent_only_lm_loss_prob:
                        text_prefix_inputs = self.vision_encoder.build_text_prefix(question_text)
                        text_prefix_inputs = {
                            k: (v.to(model_device) if hasattr(v, "to") else v)
                            for k, v in text_prefix_inputs.items()
                        }
                        text_prefix_out = mm_model(
                            input_ids=text_prefix_inputs["input_ids"],
                            attention_mask=text_prefix_inputs.get("attention_mask"),
                            use_cache=True,
                        )
                        lm_prefix_kv = text_prefix_out.past_key_values

                answer_text = answer_texts[sample_idx]
                answer_ids = self.tokenizer(
                    [answer_text], return_tensors="pt", add_special_tokens=False
                ).to(model_device)["input_ids"]
                if self.max_answer_tokens and answer_ids.shape[1] > self.max_answer_tokens:
                    answer_ids = answer_ids[:, : self.max_answer_tokens]
                eos_id = self.tokenizer.eos_token_id
                if eos_id is not None:
                    eos_col = torch.full((1, 1), eos_id, dtype=torch.long, device=model_device)
                    answer_ids = torch.cat([answer_ids, eos_col], dim=1)
                answer_embeds = embed_tokens(answer_ids)  # [1,a,H]

                # Continue with [<img_begin>][predicted_latent x T][<img_end>][answer].
                lm_in_embeds = torch.cat(
                    [img_begin_embeds, predicted_latent.to(model_dtype), img_end_embeds, answer_embeds],
                    dim=1,
                )  # [1, 1+T+1+a, H]
                _stage_log(f"sample {sample_idx}: lm pass-2 start")
                lm_out = mm_model(
                    inputs_embeds=lm_in_embeds,
                    past_key_values=lm_prefix_kv,
                    use_cache=False,
                    output_hidden_states=False,
                )
                _stage_log(f"sample {sample_idx}: lm pass-2 done")
                lm_hidden = lm_out.last_hidden_state  # [1, 1+T+1+a, H]
                # Supervise answer prediction from <img_end> onward; tail sequence layout:
                #   [<img_begin>] [latent×T] [<img_end>] [ans_0..ans_{a-1}]
                # The hidden state at <img_end> predicts ans_0, so slicing begins at position 1+T.
                start = 1 + num_vision_tokens
                slice_hidden = lm_hidden[:, start:, :]                # [1, 1+a, H]
                logits = self.llm_lm_head(slice_hidden)               # [1, 1+a, V]
                labels = torch.cat([img_end_ids, answer_ids], dim=1)  # [1, 1+a]
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                flat_logits = shift_logits.view(-1, shift_logits.size(-1)).float()
                flat_labels = shift_labels.view(-1)
                per_token_ce = CrossEntropyLoss(reduction="none")(flat_logits, flat_labels)
                lm_l = per_token_ce.mean()
                answer_hidden = slice_hidden[:, 1:, :]
                alignment_loss = self._compute_alignment_loss(
                    answer_text=answer_text,
                    answer_ids=answer_ids,
                    answer_hidden=answer_hidden,
                    sample_meta=sample_meta,
                    embed_tokens=embed_tokens,
                    model_device=model_device,
                    model_dtype=model_dtype,
                )
                if alignment_loss is not None:
                    all_alignment_losses.append(alignment_loss)
                copy_aux_loss = self._compute_copy_aux_loss(
                    answer_text=answer_text,
                    answer_ids=answer_ids,
                    answer_hidden=answer_hidden,
                    sample_meta=sample_meta,
                    embed_tokens=embed_tokens,
                    model_device=model_device,
                    model_dtype=model_dtype,
                )
                if copy_aux_loss is not None:
                    all_copy_aux_losses.append(copy_aux_loss)
                if self.use_faithfulness_loss and self.faithfulness_loss_weight > 0:
                    token_weights = build_faithfulness_token_weights(
                        self.tokenizer,
                        answer_text,
                        sample_meta,
                        boost=self.faithfulness_token_boost,
                        max_tokens=shift_labels.shape[1],
                        min_match_score=self.faithfulness_min_match_score,
                        min_ocr_confidence=self.faithfulness_min_ocr_confidence,
                        unique_match_only=self.faithfulness_unique_match_only,
                        max_token_weight=self.faithfulness_max_token_weight,
                    )
                    if token_weights:
                        weight_tensor = torch.tensor(
                            token_weights,
                            device=flat_logits.device,
                            dtype=per_token_ce.dtype,
                        )
                        if weight_tensor.numel() == per_token_ce.numel():
                            weighted = per_token_ce * weight_tensor
                            faithfulness_loss = weighted.mean() - per_token_ce.mean()
                            all_faithfulness_losses.append(faithfulness_loss)
                all_lm_losses.append(lm_l)
                del lm_out, lm_hidden, logits
                if text_prefix_out is not None:
                    del text_prefix_out

            del prefix_out, prefix_kv
            _stage_log(f"sample {sample_idx}: sample forward done")

        vision_loss = torch.stack(all_vision_losses).mean() if all_vision_losses else None
        lm_loss = torch.stack(all_lm_losses).mean() if all_lm_losses else None
        faithfulness_loss = torch.stack(all_faithfulness_losses).mean() if all_faithfulness_losses else None
        alignment_loss = torch.stack(all_alignment_losses).mean() if all_alignment_losses else None
        copy_aux_loss = torch.stack(all_copy_aux_losses).mean() if all_copy_aux_losses else None
        del target_vision_embeds_list, all_vision_losses, all_lm_losses, all_faithfulness_losses, all_alignment_losses, all_copy_aux_losses
        _stage_log("forward end")


        # 5) Total loss.
        total_loss = None
        if return_loss:
            if self.use_uncertainty_weighting:
                total_loss, _ = self.loss_functions.compute_weighted_loss(
                    vision_loss, lm_loss,
                    self.vision_loss_weight, self.lm_loss_weight,
                    self.use_uncertainty_weighting, self.log_var_vision, self.log_var_lm,
                )
            else:
                if vision_loss is not None and lm_loss is not None:
                    total_loss = self.vision_loss_weight * vision_loss + self.lm_loss_weight * lm_loss
                elif vision_loss is not None:
                    total_loss = self.vision_loss_weight * vision_loss
                elif lm_loss is not None:
                    total_loss = self.lm_loss_weight * lm_loss
            if total_loss is not None and faithfulness_loss is not None and self.faithfulness_loss_weight > 0:
                total_loss = total_loss + self.faithfulness_loss_weight * faithfulness_loss
            if total_loss is not None and alignment_loss is not None and self.alignment_loss_weight > 0:
                total_loss = total_loss + self.alignment_loss_weight * alignment_loss
            if total_loss is not None and copy_aux_loss is not None and self.copy_aux_loss_weight > 0:
                total_loss = total_loss + self.copy_aux_loss_weight * copy_aux_loss

        result = {
            "loss": total_loss,
            "vision_loss": vision_loss.detach() if vision_loss is not None else None,
            "lm_loss": lm_loss.detach() if lm_loss is not None else None,
            "faithfulness_loss": faithfulness_loss.detach() if faithfulness_loss is not None else None,
            "alignment_loss": alignment_loss.detach() if alignment_loss is not None else None,
            "copy_aux_loss": copy_aux_loss.detach() if copy_aux_loss is not None else None,
            "predicted_vision_embeds": None,
            "target_vision_embeds": None,
            "num_vision_tokens": num_vision_tokens_list,
            "routing": routing_stats,
        }
        del embed_tokens, num_vision_tokens_list
        return result


    def generate(
        self,
        question_text: str,
        image=None,  # Document image (path or PIL Image) supplied to the KIE student.
        cot_text: Optional[str] = None,  # Unused: OCR text is unavailable at inference.
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        verbose: bool = False,
        max_vision_tokens: int = 256,  # Maximum number of latent tokens.
        stop_threshold: float = 0.02,
        sample_meta: Optional[Dict[str, Any]] = None,
        **generation_kwargs,
    ) -> str:
        """Multimodal KIE inference: Image/instruction prefix, parallel latents, then autoregressive JSON decoding."""
        if image is None:
            raise ValueError("KIE generate requires image (a document image path or PIL image).")
        with torch.no_grad():
            try:
                model_device = next(self.language_model.parameters()).device
            except Exception:
                model_device = torch.device(self.device) if isinstance(self.device, str) else self.device

            model_dtype = self.language_model.dtype
            mm_model = self.vision_encoder.get_mm_model()
            embed_tokens = self.language_model.get_input_embeddings()

            if isinstance(image, Image.Image):
                pil_image = image.convert("RGB")
            else:
                pil_image = Image.open(image).convert("RGB")

            # 1) Forward the multimodal document-image and instruction prefix.
            prefix_inputs = self.vision_encoder.build_document_prefix(pil_image, question_text)
            prefix_inputs = {
                k: (v.to(model_device) if hasattr(v, "to") else v)
                for k, v in prefix_inputs.items()
            }
            if "pixel_values" in prefix_inputs:
                prefix_inputs["pixel_values"] = prefix_inputs["pixel_values"].to(model_dtype)

            prefix_out = mm_model(
                input_ids=prefix_inputs["input_ids"],
                attention_mask=prefix_inputs.get("attention_mask"),
                pixel_values=prefix_inputs.get("pixel_values"),
                image_grid_thw=prefix_inputs.get("image_grid_thw"),
                mm_token_type_ids=prefix_inputs.get("mm_token_type_ids"),
                use_cache=True,
            )
            prefix_kv = prefix_out.past_key_values
            prefix_len = prefix_kv.get_seq_length()

            # 2) Predict latents in parallel, as in training: [<img_begin>][<img> x T][<img_end>].
            if self.use_adaptive_routing:
                route_info = choose_adaptive_rot_route(
                    sample_meta,
                    default_tokens=max_vision_tokens,
                    fast_tokens=min(self.adaptive_fast_tokens, max(1, max_vision_tokens)),
                    short_tokens=min(self.adaptive_short_tokens, max(1, max_vision_tokens)),
                    full_tokens=min(self.adaptive_full_tokens, max(1, max_vision_tokens)),
                    fast_threshold=self.adaptive_fast_threshold,
                    short_threshold=self.adaptive_short_threshold,
                    disable_fast_route=self.adaptive_disable_fast_route,
                )
                num_vision_tokens = max(1, int(route_info["vision_tokens"]))
            else:
                route_info = {"route": "disabled", "vision_tokens": int(max_vision_tokens), "complexity_score": None}
                num_vision_tokens = int(max_vision_tokens)
            img_begin_ids = torch.full((1, 1), self.img_begin_token_id, dtype=torch.long, device=model_device)
            img_end_ids = torch.full((1, 1), self.img_end_token_id, dtype=torch.long, device=model_device)
            img_begin_embeds = self._special_token_embeds("img_begin", 1, 1, model_device, model_dtype)
            img_end_embeds = self._special_token_embeds("img_end", 1, 1, model_device, model_dtype)
            img_query_embeds = self._special_token_embeds(
                "img_token", 1, num_vision_tokens, model_device, model_dtype
            )

            vision_in_embeds = torch.cat([img_begin_embeds, img_query_embeds, img_end_embeds], dim=1)
            v_out = mm_model(
                inputs_embeds=vision_in_embeds,
                past_key_values=prefix_kv,
                use_cache=True,
            )
            v_hidden = v_out.last_hidden_state  # [1, 1+T+1, H]
            prefix_kv.crop(prefix_len)  # Restore the prefix-only cache for continuation with predicted_latent.
            if self.projection_head is not None:
                # Match training by selecting only the T <img> query positions (1..T), excluding <img_begin>.
                predicted_latent = self.projection_head(v_hidden[:, 1 : 1 + num_vision_tokens, :])  # [1,T,H]
            else:
                predicted_latent = v_hidden[:, 1 : 1 + num_vision_tokens, :]
            del v_out, v_hidden

            # 3) Rebuild [<img_begin>][latent][<img_end>] with predicted_latent, cache it, then decode the answer.
            tail_in = torch.cat(
                [img_begin_embeds, predicted_latent.to(model_dtype), img_end_embeds], dim=1
            )
            tail_out = mm_model(
                inputs_embeds=tail_in,
                past_key_values=prefix_kv,
                use_cache=True,
            )
            kv_cache = tail_out.past_key_values
            last_hidden = tail_out.last_hidden_state[:, -1:, :]  # <img_end> position predicts answer_0.
            del tail_out, prefix_out

            answer_ids = []
            eos_id = self.tokenizer.eos_token_id
            # Mask the <img_begin>/<img>/<img_end> bridge tokens. llm_lm_head shares embedding weights,
            # and these tokens have much larger embedding norms (~45 versus ~0.7 for ordinary tokens).
            # Their tied logits can dominate the first answer position (e.g., +470). Because <img_end>
            # is not EOS, this can cause repeated <img_end> output. Set their logits to -inf during generation.
            suppress_ids = [
                tid for tid in (
                    getattr(self, "img_begin_token_id", None),
                    getattr(self, "img_token_id", None),
                    getattr(self, "img_end_token_id", None),
                )
                if isinstance(tid, int) and tid >= 0
            ]
            for step in range(max_new_tokens):
                logits = self.llm_lm_head(last_hidden).squeeze(1)  # [1, V]
                if suppress_ids:
                    logits[:, suppress_ids] = float("-inf")
                if temperature > 0:
                    probs = torch.softmax(logits / temperature, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)
                else:
                    next_token = torch.argmax(logits, dim=-1, keepdim=True)
                next_token_id = next_token.item()
                if next_token_id == eos_id:
                    break
                answer_ids.append(next_token_id)
                lm_out = mm_model(
                    inputs_embeds=embed_tokens(next_token),
                    past_key_values=kv_cache,
                    use_cache=True,
                )
                kv_cache = lm_out.past_key_values
                last_hidden = lm_out.last_hidden_state[:, -1:, :]
                del lm_out
                if verbose and (step + 1) % 20 == 0:
                    print(f"  Generated {step + 1} answer tokens...")

            answer = self.tokenizer.decode(answer_ids, skip_special_tokens=True) if answer_ids else ""
            return answer
