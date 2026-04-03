import torch
import torch.nn as nn
import math
import torch.nn.functional as F
from typing import Optional, Callable, Any, Tuple


class FiLMModulation(nn.Module):
    """FiLM (Feature-wise Linear Modulation) layer for theta conditioning."""
    
    def __init__(self, d_model: int, theta_dim: int = 2):
        super().__init__()
        # map theta [cos, sin] to gamma and beta
        self.gamma_proj = nn.Sequential(
            nn.Linear(theta_dim, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, d_model)
        )
        self.beta_proj = nn.Sequential(
            nn.Linear(theta_dim, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, d_model)
        )
    
    def forward(self, tokens: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        """
        Args:
            tokens: (B, N, D) - patch tokens
            theta: (B, 2) - [cos, sin] angle vector
        Returns:
            modulated_tokens: (B, N, D)
        """
        gamma = self.gamma_proj(theta).unsqueeze(1)  # (B, 1, D)
        beta = self.beta_proj(theta).unsqueeze(1)    # (B, 1, D)
        
        # FiLM: tokens * gamma + beta
        return tokens * gamma + beta

class CrossAttentionLayer(nn.Module):
    """Cross-Attention layer with kv_scale and attn_bias support."""
    
    def __init__(self, d_model: int, num_heads: int = 8, dropout: float = 0.1, d_ff: Optional[int] = None, use_ffn: bool = True):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        assert self.head_dim * num_heads == d_model, "d_model must be divisible by num_heads"
        
        # Pre-normalization layers
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_m = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model) if use_ffn else None
        
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        # FFN components (optional)
        self.use_ffn = use_ffn
        if use_ffn:
            d_ff = d_ff or 4 * d_model
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_ff, d_model),
                nn.Dropout(dropout)
            )
        
        self.dropout = nn.Dropout(dropout)
        self.scale = 1.0 / math.sqrt(self.head_dim)
        
    def forward(self, q_tokens: torch.Tensor, mem_tokens: torch.Tensor, 
                kv_scale: Optional[torch.Tensor] = None, attn_bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            q_tokens: (B, N_q, D) - query tokens from target image
            mem_tokens: (B, N_mem, D) - memory tokens from reference images
            kv_scale: (B, N_mem) - scaling factors for K/V, optional
            attn_bias: (B, N_mem) - attention bias to add to logits, optional
        Returns:
            output: (B, N_q, D) - attended query tokens
        """
        B, N_q, D = q_tokens.shape
        B_mem, N_mem, D_mem = mem_tokens.shape
        assert B == B_mem and D == D_mem
        
        residual = q_tokens
        # Pre-normalization
        q_norm = self.norm_q(q_tokens)  # (B, N_q, D)
        mem_norm = self.norm_m(mem_tokens)  # (B, N_mem, D)
        
        # Project to Q, K, V
        Q = self.q_proj(q_norm)  # (B, N_q, D)
        K = self.k_proj(mem_norm)  # (B, N_mem, D)
        V = self.v_proj(mem_norm)  # (B, N_mem, D)
        
        # Apply kv_scale if provided
        if kv_scale is not None:
            # kv_scale: (B, N_mem) -> (B, N_mem, 1)
            scale_factor = kv_scale.unsqueeze(-1)  # (B, N_mem, 1)
            K = K * scale_factor.sqrt()
            V = V * scale_factor
        
        # Reshape for multi-head attention
        Q = Q.view(B, N_q, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, N_q, head_dim)
        K = K.view(B, N_mem, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, N_mem, head_dim)
        V = V.view(B, N_mem, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, N_mem, head_dim)
        
        # Compute attention scores
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale  # (B, H, N_q, N_mem)
        
        # Apply attention bias if provided
        if attn_bias is not None:
            # attn_bias: (B, N_mem) -> (B, 1, 1, N_mem)
            bias = attn_bias.unsqueeze(1).unsqueeze(1)  # (B, 1, 1, N_mem)
            attn_scores = attn_scores + bias
        
        # Apply softmax
        attn_weights = F.softmax(attn_scores, dim=-1)  # (B, H, N_q, N_mem)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        out = torch.matmul(attn_weights, V)  # (B, H, N_q, head_dim)
        
        # Reshape back
        out = out.transpose(1, 2).contiguous().view(B, N_q, D)  # (B, N_q, D)
        
        # Final projection
        out = self.out_proj(out)
        out = self.dropout(out)
        
        # Residual connection
        out = residual + out  # (B, N_q, D)
        
        # 2. FFN with residual connection and pre-norm (optional)
        if self.use_ffn and self.norm2 is not None:  
            residual2 = out
            out = self.norm2(out)
            out = self.ffn(out)
            out = residual2 + out  # (B, N_q, D)
        
        return out

class TransformerRegressor(nn.Module):
    """Transformer encoder with Cross-Attention for reference image fusion.

    - Uses target image patch tokens as Query
    - Uses reference image patch tokens (FiLM modulated) as Key/Value
    - Applies Cross-Attention with similarity-based weighting and gating
    - Adds learnable CLS token for global aggregation
    - Predicts 2D vector with optional normalization to unit length
    """

    def __init__(self,
                 token_dim: int = 512,
                 d_model: int = 512,
                 num_layers: int = 6,
                 num_heads: int = 8,
                 dim_feedforward: int = 2048,
                 dropout: float = 0.1,
                 normalize_output: bool = True,
                 K: int = 0,
                 use_contact_point: bool = False,
                 ablation_mode: str = "full"):
        super().__init__()

        self.K = K
        self.d_model = d_model
        self.ablation_mode = ablation_mode
        self.input_proj = nn.Linear(token_dim, d_model) if token_dim != d_model else nn.Identity()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # position encoding (only support target image tokens)
        max_seq_len = 1024 + 1  # 目标图tokens + CLS
        self.pos_embed = nn.Parameter(torch.zeros(1, max_seq_len, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        
        
        if K > 0:
            self.bias_alpha = nn.Parameter(torch.tensor(1.0)) 
            # FiLM modulation module
            self.film_modulation = FiLMModulation(d_model, theta_dim=2)
            
            # Reference ID embedding - add different embedding for each reference image patch
            self.ref_id_embed = nn.Parameter(torch.zeros(K, 1, d_model))
            nn.init.trunc_normal_(self.ref_id_embed, std=0.02)
            
            # Cross-Attention layer
            self.cross_attention = CrossAttentionLayer(d_model, num_heads, dropout)
            
            # Gating MLP: used to calculate reference image weights
            self.gating_mlp = nn.Sequential(
                nn.Linear(d_model * 2, d_model),  # target_global + ref_global
                nn.ReLU(),
                nn.Linear(d_model, 1),
                nn.Sigmoid()
            )

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation='gelu'
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 2)
        )
        self.normalize_output = normalize_output
        self.use_contact_point = use_contact_point
        
        # FiLM modulation for query tokens (using contact point [x_norm, y_norm])
        if use_contact_point:
            self.film_query_contact = FiLMModulation(d_model, theta_dim=2)
        
    def forward(self, tokens: torch.Tensor, similar_tokens=None, similar_thetas=None, sim_scores=None, contact_point: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            tokens: (B, N, D) - target image patch tokens
            similar_tokens: (B, K, N_sim, D) - similar images patch tokens, optional
            similar_thetas: (B, K, 2) - similar images theta vectors, optional
            sim_scores: (B, K) - similarity scores for each reference image, optional
        Returns:
            vec: (B, 2) - predicted direction vector
        """
        # Project target tokens
        q_tokens = self.input_proj(tokens)  # (B, N, D)
        B, N, D = q_tokens.shape
        
        # FiLM modulation for query tokens (using contact point [x_norm, y_norm])
        if self.use_contact_point and contact_point is not None:
            q_tokens = self.film_query_contact(q_tokens, contact_point)
        
        # add position encoding to target tokens
        # q_tokens = q_tokens + self.pos_embed[:, :N, :]
        
        # process reference image tokens (if exists)
        if self.K > 0 and similar_tokens is not None and similar_thetas is not None:
            # similar_tokens: (B, K, N_sim, D)
            # similar_thetas: (B, K, 2)
            B_sim, K, N_sim, D_sim = similar_tokens.shape
            assert B_sim == B and K == self.K
            
            # Project similar tokens
            similar_x = self.input_proj(similar_tokens.view(-1, N_sim, D_sim))  # (B*K, N_sim, D)
            similar_x = similar_x.view(B, K, N_sim, D)  # (B, K, N_sim, D)
            
            # apply FiLM modulation for each reference image
            modulated_similar_tokens = []
            ref_global_features = []  # 存储每个参考图的全局特征
            
            for k in range(K):
                sim_tokens_k = similar_x[:, k, :, :]  # (B, N_sim, D)
                sim_theta_k = similar_thetas[:, k, :]  # (B, 2)
                
                # FiLM modulation
                modulated_k = self.film_modulation(sim_tokens_k, sim_theta_k)  # (B, N_sim, D)
                
                # add reference ID embedding
                modulated_k = modulated_k + self.ref_id_embed[k:k+1, :, :]  # (B, N_sim, D)
                
                modulated_similar_tokens.append(modulated_k)
                
                # calculate global feature for each reference image (for gating)
                ref_global = modulated_k.mean(dim=1)  # (B, D)
                ref_global_features.append(ref_global)
            
            # concatenate all reference image tokens
            mem_tokens = torch.cat(modulated_similar_tokens, dim=1)  # (B, K*N_sim, D)
            ref_global_features = torch.stack(ref_global_features, dim=1)  # (B, K, D)
            
            # calculate global feature for target image
            target_global = q_tokens.mean(dim=1)  # (B, D)
            
            # calculate gating weights
            gating_weights = []
            for k in range(K):
                # concatenate target global feature and k-th reference image global feature
                combined_feat = torch.cat([target_global, ref_global_features[:, k, :]], dim=1)  # (B, 2*D)
                gating_k = self.gating_mlp(combined_feat).squeeze(-1)  # (B,)
                gating_weights.append(gating_k)
            
            gating_weights = torch.stack(gating_weights, dim=1)  # (B, K)
            gating_weights = gating_weights.clamp_min(1e-3)
            
            # calculate final reference weights based on ablation experiment mode
            if self.ablation_mode == "full":
                # (a) all components: similarity weight + learned gating
                if sim_scores is not None:
                    sim_weights = F.softmax(sim_scores, dim=1)  # (B, K)
                    final_weights = sim_weights * gating_weights  # (B, K)
                    attn_bias_scores = self.bias_alpha * sim_scores
                else:
                    # if no similarity score, only use gating weights
                    final_weights = gating_weights  # (B, K)
                    attn_bias_scores = torch.log(gating_weights + 1e-8)
                    
            elif self.ablation_mode == "sim_only":
                # (b) only similarity weight (remove gating)
                if sim_scores is not None:
                    final_weights = F.softmax(sim_scores, dim=1)  # (B, K)
                    attn_bias_scores = self.bias_alpha * sim_scores
                else:
                    # if no similarity score, fallback to uniform weights
                    final_weights = torch.ones_like(gating_weights) / K  # (B, K)
                    attn_bias_scores = torch.zeros_like(gating_weights)
                    
            elif self.ablation_mode == "gating_only":
                # (c) only learned gating (no similarity weight)
                final_weights = gating_weights  # (B, K)
                attn_bias_scores = torch.log(gating_weights + 1e-8)
                
            elif self.ablation_mode == "uniform":
                # (d) uniform average (neither similarity weight nor gating)
                final_weights = torch.ones_like(gating_weights) / K  # (B, K)
                attn_bias_scores = torch.zeros_like(gating_weights)
                
            else:
                raise ValueError(f"Unknown ablation_mode: {self.ablation_mode}. "
                               f"Must be one of ['full', 'sim_only', 'gating_only', 'uniform']")
            
            final_weights  = (final_weights / (final_weights.sum(dim=1, keepdim=True) + 1e-8)).clamp_min(1e-6)
            
            # broadcast weights to all patches of each reference image
            kv_scale = torch.repeat_interleave(final_weights, N_sim, dim=1)  # (B, K*N_sim)
            attn_bias = torch.repeat_interleave(attn_bias_scores, N_sim, dim=1)  # (B, K*N_sim)
            
            # execute Cross-Attention
            attended_q = self.cross_attention(q_tokens, mem_tokens, kv_scale, attn_bias)  # (B, N, D)
            
            # use attended query tokens
            x = attended_q # (B, N, D)
        else:
            # if no reference image, directly use target tokens
            x = q_tokens
        
        # add CLS token
        B, seq_len, D = x.shape
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)  # (B, 1 + seq_len, D)
        
        # add position encoding to CLS token
        pe = self.pos_embed[:, :seq_len + 1, :]
        x = x + pe
        
        # Transformer encoder
        x = self.encoder(x)
        cls_out = x[:, 0, :]  # get CLS token output
        
        # prediction head
        vec = self.head(cls_out)
        if self.normalize_output:
            # vec = torch.tanh(vec)  # (optional)
            vec = vec / (vec.norm(dim=-1, keepdim=True) + 1e-8)
        return vec