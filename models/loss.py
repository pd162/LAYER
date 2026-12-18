# Supplementary release: extracted/adapted from the supplied source snapshot.
# Packaging changes are documented in docs/CHANGES.md; see THIRD_PARTY_NOTICES.md.
"""
Numerically stable loss functions.

Provides several loss functions with safeguards against NaN values.
"""

import torch
import torch.nn.functional as F
from typing import Optional, Tuple, Dict


class StableLossFunctions:
    """
    Numerically stable loss functions.
    
    Available loss functions with safeguards against NaN values:
    1. MSE Loss: Basic L2 distance.
    2. Cosine Loss: Cosine similarity with numerical safeguards.
    3. KL Divergence: Distribution alignment.
    4. Huber Loss: Combines the benefits of MSE and MAE.
    5. Combined Loss: A weighted combination of losses.
    """
    
    def __init__(self, loss_type: str = "stable_similarity"):
        """
        Initialize the loss function.
        
        Args:
            loss_type: Loss function type.
                - "stable_similarity": Combined loss (recommended).
                - "mse_only": MSE loss only.
                - "cosine_only": Cosine similarity with numerical safeguards.
                - "kl_only": KL divergence loss.
                - "huber": Huber loss.
        """
        self.loss_type = loss_type
    
    def compute_vision_loss(self, predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute the vision embedding loss.
        
        Args:
            predicted: Predicted embeddings of shape [batch_size, num_tokens, hidden_dim].
            target: Target embeddings of shape [batch_size, num_tokens, hidden_dim].
            
        Returns:
            loss: Scalar loss value.
        """
        if self.loss_type == 'stable_similarity':
            return self._compute_stable_similarity_loss(predicted, target)
        elif self.loss_type == 'mse_only':
            return F.mse_loss(predicted, target)
        elif self.loss_type == 'mse_cosine':
            # Visual-latent distillation emphasizes hidden-state direction and semantic structure.
            # Raw MSE can be very small and appear flat; add a lightly weighted cosine term.
            return F.mse_loss(predicted, target) + 0.1 * self._compute_safe_cosine_loss(predicted, target)
        elif self.loss_type == 'cosine_only':
            return self._compute_safe_cosine_loss(predicted, target)
        elif self.loss_type == 'kl_only':
            return self._compute_kl_divergence_loss(predicted, target)
        elif self.loss_type == 'huber':
            return self._compute_huber_loss(predicted, target)
        else:
            return self._compute_stable_similarity_loss(predicted, target)
    
    def _compute_stable_similarity_loss(self, predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute a numerically stable vector similarity loss.
        
        Combine several loss functions with safeguards against NaN values:
        1. MSE Loss: Basic L2 distance.
        2. Cosine Loss: Cosine similarity with numerical safeguards.
        3. KL Divergence: Distribution alignment.
        
        Args:
            predicted: Predicted embeddings of shape [batch_size, num_tokens, hidden_dim].
            target: Target embeddings of shape [batch_size, num_tokens, hidden_dim].
            
        Returns:
            loss: Scalar loss value.
        """
        # 1. MSE loss (L2 distance): A stable base loss.
        mse_loss = F.mse_loss(predicted, target)
        
        # 2. Cosine similarity loss with numerical safeguards.
        cosine_loss = self._compute_safe_cosine_loss(predicted, target)
        
        # 3. KL divergence loss (treat embeddings as probability distributions).
        kl_loss = self._compute_kl_divergence_loss(predicted, target)
        
        # 4. Combined loss: Weighted average.
        # MSE provides stability, cosine captures direction, and KL aligns distributions.
        total_loss = 0.5 * mse_loss + 0.3 * cosine_loss + 0.2 * kl_loss
        
        return total_loss
    
    def _compute_safe_cosine_loss(self, predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute cosine similarity loss with numerical safeguards.
        
        Use the following strategies to avoid NaN values:
        1. Check vector norms.
        2. Normalize safely.
        3. Clamp cosine similarities.
        4. Provide a fallback.
        """
        # Compute vector norms.
        pred_norm = torch.norm(predicted, dim=-1, keepdim=True)
        target_norm = torch.norm(target, dim=-1, keepdim=True)
        
        # Check for zero or near-zero vectors.
        min_norm_threshold = 1e-6
        zero_pred_mask = pred_norm < min_norm_threshold
        zero_target_mask = target_norm < min_norm_threshold
        
        if zero_pred_mask.any() or zero_target_mask.any():
            # Fall back to MSE when zero or near-zero vectors are present.
            return F.mse_loss(predicted, target)
        
        # Normalize safely.
        pred_normalized = predicted / (pred_norm + 1e-8)
        target_normalized = target / (target_norm + 1e-8)
        
        # Compute cosine similarity.
        cos_sim = F.cosine_similarity(pred_normalized, target_normalized, dim=-1)
        
        # Clamp cosine similarities for numerical stability.
        cos_sim = torch.clamp(cos_sim, -1.0 + 1e-6, 1.0 - 1e-6)
        
        # Compute the loss: 1 - cosine_similarity.
        cosine_loss = (1 - cos_sim).mean()
        
        # Check whether the result is finite.
        if torch.isnan(cosine_loss) or torch.isinf(cosine_loss):
            return F.mse_loss(predicted, target)
        
        return cosine_loss
    
    def _compute_kl_divergence_loss(self, predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute the KL divergence loss.
        
        Convert embedding vectors to probability distributions, then compute KL divergence.
        This compares normalized distributions rather than raw embedding distances.
        """
        # Convert embeddings to probability distributions using softmax.
        pred_probs = F.softmax(predicted, dim=-1)
        target_probs = F.softmax(target, dim=-1)
        
        # Compute KL(target || predicted).
        # Use log_softmax and KL divergence for numerical stability.
        log_pred_probs = F.log_softmax(predicted, dim=-1)
        
        # KL divergence = sum(target_probs * log(target_probs / pred_probs))
        # = sum(target_probs * log(target_probs)) - sum(target_probs * log(pred_probs))
        kl_loss = F.kl_div(log_pred_probs, target_probs, reduction='batchmean')
        
        # Check whether the result is finite.
        if torch.isnan(kl_loss) or torch.isinf(kl_loss):
            return F.mse_loss(predicted, target)
        
        return kl_loss
    
    def _compute_huber_loss(self, predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute the Huber loss.
        
        Huber loss combines the benefits of MSE and MAE:
        - A quadratic term for small errors provides smooth gradients.
        - A linear term for large errors reduces sensitivity to outliers.
        - These properties support numerical stability.
        """
        return F.huber_loss(predicted, target, delta=1.0)
    
    def compute_weighted_loss(
        self, 
        vision_loss: torch.Tensor, 
        lm_loss: Optional[torch.Tensor],
        vision_loss_weight: float = 1.0,
        lm_loss_weight: float = 1.0,
        use_uncertainty_weighting: bool = False,
        log_var_vision: Optional[torch.Tensor] = None,
        log_var_lm: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute the weighted loss.
        
        Args:
            vision_loss: Vision loss.
            lm_loss: Optional language modeling loss.
            vision_loss_weight: Vision loss weight.
            lm_loss_weight: Language modeling loss weight.
            use_uncertainty_weighting: Whether to use uncertainty weighting.
            log_var_vision: Uncertainty parameter for the vision loss.
            log_var_lm: Uncertainty parameter for the language modeling loss.
            
        Returns:
            total_loss: Total loss.
            loss_info: Dictionary of loss details.
        """
        loss_info = {}
        
        if use_uncertainty_weighting and log_var_vision is not None and log_var_lm is not None:
            # Clamp log_var for numerical stability.
            log_var_vision_clamped = torch.clamp(log_var_vision, -10.0, 10.0)
            log_var_lm_clamped = torch.clamp(log_var_lm, -10.0, 10.0)
            
            # Uncertainty weighting (Kendall et al., 2018).
            # L = (1/2σ₁²) * L_vision + (1/2σ₂²) * L_lm + log(σ₁) + log(σ₂)
            precision_vision = torch.exp(-log_var_vision_clamped)  # 1/σ₁²
            precision_lm = torch.exp(-log_var_lm_clamped)          # 1/σ₂²
            
            weighted_vision_loss = 0.5 * precision_vision * vision_loss + 0.5 * log_var_vision_clamped
            
            if lm_loss is not None:
                weighted_lm_loss = 0.5 * precision_lm * lm_loss + 0.5 * log_var_lm_clamped
                total_loss = weighted_vision_loss + weighted_lm_loss
                
                loss_info = {
                    "sigma_vision": torch.exp(0.5 * log_var_vision_clamped).item(),
                    "sigma_lm": torch.exp(0.5 * log_var_lm_clamped).item(),
                    "precision_vision": precision_vision.item(),
                    "precision_lm": precision_lm.item(),
                }
            else:
                total_loss = weighted_vision_loss
                loss_info = {
                    "sigma_vision": torch.exp(0.5 * log_var_vision_clamped).item(),
                }
        else:
            if lm_loss is not None:
                total_loss = vision_loss_weight * vision_loss + lm_loss_weight * lm_loss
            else:
                total_loss = vision_loss_weight * vision_loss
        
        return total_loss


# Convenience functions.
def compute_stable_vision_loss(predicted: torch.Tensor, target: torch.Tensor, loss_type: str = "stable_similarity") -> torch.Tensor:
    """
    Convenience function for computing a stable vision loss.
    
    Args:
        predicted: Predicted embeddings.
        target: Target embeddings.
        loss_type: Loss function type.
        
    Returns:
        Loss value.
    """
    loss_fn = StableLossFunctions(loss_type)
    return loss_fn.compute_vision_loss(predicted, target)


def compute_weighted_loss(
    vision_loss: torch.Tensor, 
    lm_loss: Optional[torch.Tensor],
    vision_loss_weight: float = 1.0,
    lm_loss_weight: float = 1.0,
    use_uncertainty_weighting: bool = False,
    log_var_vision: Optional[torch.Tensor] = None,
    log_var_lm: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Convenience function for computing the weighted loss.
    
    Args:
        vision_loss: Vision loss.
        lm_loss: Language modeling loss.
        vision_loss_weight: Vision loss weight.
        lm_loss_weight: Language modeling loss weight.
        use_uncertainty_weighting: Whether to use uncertainty weighting.
        log_var_vision: Uncertainty parameter for the vision loss.
        log_var_lm: Uncertainty parameter for the language modeling loss.
        
    Returns:
        Total loss and loss information.
    """
    loss_fn = StableLossFunctions()
    return loss_fn.compute_weighted_loss(
        vision_loss, lm_loss, vision_loss_weight, lm_loss_weight,
        use_uncertainty_weighting, log_var_vision, log_var_lm
    )
