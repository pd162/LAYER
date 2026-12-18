# Supplementary release: extracted/adapted from the supplied source snapshot.
# Packaging changes are documented in docs/CHANGES.md; see THIRD_PARTY_NOTICES.md.
"""
CoT compressor model.
Render textual CoT as images, then compress them with an OCR encoder.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple, Dict, Any, List
from PIL import Image

from .cot_compressor import CoTCompressor, SimpleBBoxEncoder
from .text_to_image import LayoutToImageRenderer, TextToImageRenderer
from .ocr_wrapper import OCRVisionEncoder
from .loss import StableLossFunctions


class SwiGLU(nn.Module):
    """
    SwiGLU activation function.
    SwiGLU(x) = (Swish(W1 @ x) ⊙ (W2 @ x)) @ W3
    Here, Swish(x) = x * sigmoid(x) = SiLU(x).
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


class LVRHead(nn.Module):
    """
        The simplest mlp w/o up_proj
    """
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.ln_q = nn.LayerNorm(hidden_size, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.mlp(self.ln_q(x))
        return x


class CoTCompressorV2(CoTCompressor):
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
        use_lora: Optional[bool] = None,  # Backward compatibility: overrides enable_lora if supplied.
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        lora_target_modules: Optional[List[str]] = None,
        use_uncertainty_weighting: bool = True,
        vision_loss_weight: float = 1.0,
        lm_loss_weight: float = 1.0,
        use_custom_llm: bool = True,
        loss_type: str = "mse_only",
        # Stage 2 training parameters.
        stage2_mode: bool = False,
        train_lm_head_only: bool = False,
        freeze_projection_head: bool = False,
        include_img_end_loss: bool = False,
        include_vision_loss: bool = True,
        latent_only_lm_loss_prob: float = 0.0,
        max_vision_tokens: int = 256,
        max_answer_tokens: int = 512,
        full_finetuning: bool = False,  # Full-parameter fine-tuning mode.
        max_pixels: Optional[int] = None,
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
        # Initialize nn.Module directly to fully customize initialization.
        nn.Module.__init__(self)  # Run the nn.Module initializer.
        debug_init = os.environ.get("ROT_DEBUG_INIT", "").strip().lower() in {"1", "true", "yes", "y", "on"}
        debug_rank = os.environ.get("LOCAL_RANK", "0")

        def _stage_log(message: str):
            if debug_init:
                print(f"[debug][rank{debug_rank}][model-init] {message}", flush=True)

        self.device = device
        self.image_size = image_size
        self.use_projection_head = use_projection_head
        
        self.enable_lora = enable_lora
        self.use_uncertainty_weighting = use_uncertainty_weighting
        self.vision_loss_weight = vision_loss_weight
        self.lm_loss_weight = lm_loss_weight
        
        # Stage 2 training configuration.
        self.stage2_mode = stage2_mode
        self.train_lm_head_only = train_lm_head_only
        self.freeze_projection_head = freeze_projection_head
        self.include_img_end_loss = include_img_end_loss
        self.include_vision_loss = include_vision_loss
        self.latent_only_lm_loss_prob = max(0.0, min(1.0, float(latent_only_lm_loss_prob)))
        self.full_finetuning = full_finetuning
        self.max_vision_tokens = max_vision_tokens
        self.max_answer_tokens = max_answer_tokens
        self.max_pixels = max_pixels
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
        # forward is inherited from cot_compressor.py. This log marker identifies the
        # two-pass KIE implementation without teacher forcing, rather than the older tokenwise path.
        self.forward_impl = "kie_two_pass_parallel_query_trainable_special_mse_cosine_v3"
        self.forward_impl_file = CoTCompressor.forward.__code__.co_filename

        # Select the loss function type.
        self.loss_type = loss_type
        self.loss_functions = StableLossFunctions(self.loss_type)
        _stage_log("StableLossFunctions ready")

        # Text renderer.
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
        _stage_log("TextToImageRenderer ready")

        # OCR vision encoder as a fixed teacher.
        # freeze_vision=True freezes SAM, CLIP, and the projector.
        # This keeps the distillation targets stable.
        _stage_log("OCRVisionEncoder init start")
        self.vision_encoder = OCRVisionEncoder(
            ocr_model_path=ocr_model_path,
            llm_model_path=llm_model_path,
            device=device,
            freeze_vision=freeze_vision,
            use_custom_llm=use_custom_llm,
            max_pixels=max_pixels,
        )
        _stage_log("OCRVisionEncoder init done")

        self.llm_loss_function = self.vision_encoder.mllm_model.loss_function
        self.llm_lm_head = self.vision_encoder.mllm_model.lm_head

        # Retrieve the tokenizer and language model.
        _stage_log("get_tokenizer start")
        self.tokenizer = self.vision_encoder.get_tokenizer()
        _stage_log("get_tokenizer done")
        _stage_log("get_language_model start")
        self.language_model = self.vision_encoder.get_language_model()
        _stage_log("get_language_model done")

        # Stage 1: Freeze the entire language model for projection-head training.
        if not self.stage2_mode:
            # Freeze the complete language model, including its submodules.
            if self.language_model:
                for param in self.language_model.parameters():
                    param.requires_grad = False
            
            # Disable LoRA in Stage 1 for projection-head training.
            if self.enable_lora:
                # Disable LoRA even if the configuration enables it.
                self.enable_lora = False
        else:
            # Stage 2: Select the training strategy from the configuration.
            
            # Strategy 1: Full-parameter fine-tuning without LoRA.
            if self.full_finetuning:
                # Unfreeze all language model parameters.
                if self.language_model:
                    for param in self.language_model.parameters():
                        param.requires_grad = True
                
                # Full-parameter fine-tuning and LoRA cannot be enabled simultaneously.
                if self.enable_lora:
                    self.enable_lora = False
                
                self._print_trainable_parameters()
            
            # Strategy 2: LoRA fine-tuning.
            elif self.enable_lora:
                # Freeze the complete language model, including its submodules.
                if self.language_model:
                    for param in self.language_model.parameters():
                        param.requires_grad = False
                
                self._apply_lora(
                    lora_r=lora_r,
                    lora_alpha=lora_alpha,
                    lora_dropout=lora_dropout,
                    target_modules=lora_target_modules
                )
                self._print_trainable_parameters()
            
            # Strategy 3: Train only lm_head (legacy mode).
            elif self.train_lm_head_only:
                # Freeze the complete language model, including its submodules.
                if self.language_model:
                    for param in self.language_model.parameters():
                        param.requires_grad = False
                
                # Refresh the lm_head reference.
                self.llm_lm_head = self.vision_encoder.mllm_model.lm_head
                # Enable gradients for all lm_head parameters.
                for param in self.llm_lm_head.parameters():
                    param.requires_grad = True
                
                self._print_trainable_parameters()
            
            # Raise an error if no training strategy is selected.
            else:
                raise ValueError(
                    "Stage 2 training requires one of the following:\n"
                    "  - full_finetuning=True (full parameter fine-tuning)\n"
                    "  - enable_lora=True (LoRA fine-tuning)\n"
                    "  - train_lm_head_only=True (legacy lm_head-only training)\n"
                    "Otherwise there are no trainable parameters!"
                )

        # Get the hidden dimension.
        # For deepseek model
        # self.hidden_dim = self.language_model.config.hidden_size
        # For Qwen3 model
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

        # Add a projection head as the trainable student.
        # Project LM hidden states into the vision embedding space.
        # Train it to predict target embeddings produced by vision_encoder.
        if use_projection_head:
            self.projection_head = nn.Sequential(
                nn.LayerNorm(self.hidden_dim, eps=1e-6),
                nn.Linear(self.hidden_dim, projection_hidden_dim),
                SwiGLU(input_dim=projection_hidden_dim, hidden_dim=projection_hidden_dim),
                nn.Linear(projection_hidden_dim, self.hidden_dim),
            )
            # self.projection_head = LVRHead(hidden_size=self.hidden_dim)
            # Match the projection_head dtype to the language_model dtype.
            self.projection_head = self.projection_head.to(dtype=self.language_model.dtype)
            # for module in self.projection_head.modules():
            #     if isinstance(module, nn.Linear):
            #         # Xavier uniform initialization with a reduced initial range.
            #         nn.init.xavier_uniform_(module.weight, gain=0.1)  # Smaller initial outputs.
            #         if module.bias is not None:
            #             nn.init.zeros_(module.bias)
            # print("✓ Projection head initialized with small weights (gain=0.1)")
        else:
            self.projection_head = None

        # Learnable log-variance parameters, log(sigma^2), for uncertainty weighting.
        # Based on Kendall et al. (2018): "Multi-Task Learning Using Uncertainty to Weigh Losses".
        if use_uncertainty_weighting:
            self.log_var_vision = nn.Parameter(torch.zeros(1))  # log(σ_vision²)
            self.log_var_lm = nn.Parameter(torch.zeros(1))      # log(σ_lm²)
        
        # Add <img_begin>, <img>, and <img_end> tokens to the tokenizer.
        new_tokens = []
        if "<img_begin>" not in self.tokenizer.vocab:
            new_tokens.append("<img_begin>")
        if "<img>" not in self.tokenizer.vocab:
            new_tokens.append("<img>")
        if "<img_end>" not in self.tokenizer.vocab:
            new_tokens.append("<img_end>")
        
        if new_tokens:
            self.tokenizer.add_tokens(new_tokens)
            # Resize token embeddings to accommodate the expanded vocabulary.
            # Resizing can recreate lm_head, so refresh its reference afterward.
            if self.language_model:
                self.language_model.resize_token_embeddings(len(self.tokenizer))
                # Refresh the lm_head reference in case resize_token_embeddings replaced it.
                self.llm_lm_head = self.vision_encoder.mllm_model.lm_head
        
        self.img_begin_token_id = self.tokenizer.vocab["<img_begin>"]
        self.img_token_id = self.tokenizer.vocab["<img>"]  # Vision token ID.
        self.img_end_token_id = self.tokenizer.vocab["<img_end>"]
        
        # Initialize learnable special-token embeddings following the LVR implementation.
        # A distinct initial norm helps distinguish latent reasoning from ordinary semantic states.
        self._init_special_token_embeddings()
        self._init_trainable_special_token_parameters()
        
        # Stage 2-specific handling.
        if self.stage2_mode:
            # Freeze projection_head after Stage 1 training.
            if self.freeze_projection_head and self.projection_head is not None:
                for param in self.projection_head.parameters():
                    param.requires_grad = False
            
            # Stage 2 training strategy.
            if self.train_lm_head_only:
                # Support legacy configurations that train only lm_head.
                # Refresh lm_head after a possible replacement by resize_token_embeddings.
                self.llm_lm_head = self.vision_encoder.mllm_model.lm_head
                # Enable gradients for all lm_head parameters.
                for param in self.llm_lm_head.parameters():
                    param.requires_grad = True
            
            # Print trainable parameter statistics.
            self._print_trainable_parameters()

    def _apply_lora(
        self,
        lora_r: int,
        lora_alpha: int,
        lora_dropout: float,
        target_modules: Optional[List[str]]
    ):
        """
        Apply LoRA to the language model.
        
        Standard LoRA procedure:
        1. Freeze all original model parameters (already done in __init__).
        2. Add trainable LoRA parameters through low-rank decomposition.
        3. Train only the LoRA parameters while keeping the original weights fixed.
        """
        try:
            from peft import LoraConfig, get_peft_model, TaskType
        except ImportError:
            raise ImportError(
                "Please install peft library: pip install peft"
            )

        # Default target modules for common Transformer architectures.
        # q_proj, k_proj, v_proj: Attention query, key, and value projections.
        # o_proj: Attention output projection.
        if target_modules is None:
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]

        # Create the LoRA configuration.
        lora_config = LoraConfig(
            r=lora_r,                          # LoRA rank.
            lora_alpha=lora_alpha,             # LoRA scaling factor.
            target_modules=target_modules,     # Modules to adapt with LoRA.
            lora_dropout=lora_dropout,         # LoRA dropout
            bias="none",                       # Do not train bias parameters.
            task_type=TaskType.CAUSAL_LM,      # Task type.
        )

        # Apply LoRA; PEFT automatically marks LoRA parameters as trainable.
        self.vision_encoder.mllm_model = get_peft_model(self.vision_encoder.mllm_model, lora_config)
    
    def _print_trainable_parameters(self):
        """Print trainable parameter statistics."""
        trainable_params = 0
        all_params = 0
        
        for name, param in self.named_parameters():
            all_params += param.numel()
            if param.requires_grad:
                trainable_params += param.numel()
        
        trainable_percent = 100 * trainable_params / all_params if all_params > 0 else 0
