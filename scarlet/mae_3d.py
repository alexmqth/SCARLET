"""Stage I 3D Support-Aware Masked Autoencoder (Teacher-MAE / Recon-MAE) and LGE Student."""

import copy
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbedding3D(nn.Module):
    """3D non-overlapping patch embedding via Conv3d."""

    def __init__(
        self,
        img_size: Tuple[int, int, int] = (32, 240, 240),
        patch_size: Tuple[int, int, int] = (4, 16, 16),
        in_channels: int = 1,
        embed_dim: int = 192,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.grid_size = tuple(i // p for i, p in zip(img_size, patch_size))
        self.num_patches = self.grid_size[0] * self.grid_size[1] * self.grid_size[2]
        self.proj = nn.Conv3d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class _Attention3D(nn.Module):
    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.attn_drop_p = dropout
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(dropout)


class TransformerBlock3D(nn.Module):
    """Pre-norm ViT block supporting valid-support attention masks."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _Attention3D(dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )


def block_with_support(block: TransformerBlock3D, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Apply a TransformerBlock3D while preventing padding tokens from entering attention."""
    z = block.norm1(x)
    a = block.attn
    b, n, c = z.shape
    q, k, v = a.qkv(z).view(b, n, 3, a.num_heads, a.head_dim).permute(2, 0, 3, 1, 4)
    z = F.scaled_dot_product_attention(
        q, k, v, attn_mask=valid[:, None, None, :], dropout_p=a.attn_drop_p if block.training else 0.0
    )
    z = a.proj_drop(a.proj(z.transpose(1, 2).reshape(b, n, c)))
    x = x + z
    x = x + block.mlp(block.norm2(x))
    return x.masked_fill(~valid[..., None], 0.0)


def support_targets(net: "SupportMAE", x: torch.Tensor, support: torch.Tensor):
    """Compute patch-level normalized reconstruction targets and valid-support mask."""
    raw = net.patchify(x)
    w = net.patchify(support.float())
    count = w.sum(-1, keepdim=True)
    mean = (raw * w).sum(-1, keepdim=True) / count.clamp_min(1.0)
    var = ((raw - mean).square() * w).sum(-1, keepdim=True) / count.clamp_min(1.0)
    target = (raw - mean) / torch.sqrt(var + 1e-6)
    valid = (count[..., 0] >= 8) & (var[..., 0] > 1e-6)
    return target, w, valid


def masked_valid_loss(
    pred: torch.Tensor, target: torch.Tensor, weights: torch.Tensor, masked: torch.Tensor
) -> torch.Tensor:
    """Equal-patient-weighted MSE over masked patches restricted to valid image support."""
    per = ((pred - target).square() * weights).sum(-1) / weights.sum(-1).clamp_min(1.0)
    count = masked.sum(1)
    if not (count > 0).all():
        raise ValueError("No informative masked patch in batch.")
    return ((per * masked).sum(1) / count).mean()


def teacher_similarity_loss(embeddings: torch.Tensor, co_leaf_matrix: torch.Tensor) -> torch.Tensor:
    """Clinical co-leaf similarity loss for Teacher-MAE: MSE((1 + cos)/2, co_leaf)."""
    normed = F.normalize(embeddings, dim=1)
    sim = 0.5 * (1.0 + normed @ normed.T)
    triu = torch.triu(torch.isfinite(co_leaf_matrix), diagonal=1)
    if not triu.any():
        return embeddings.new_zeros(())
    return ((sim[triu] - co_leaf_matrix[triu]) ** 2).mean()


class SupportMAE(nn.Module):
    """Support-aware 3D Masked Autoencoder used for Stage I Teacher-MAE and Recon-MAE."""

    def __init__(
        self,
        img_size: Tuple[int, int, int] = (32, 240, 240),
        patch_size: Tuple[int, int, int] = (4, 16, 16),
        in_channels: int = 1,
        embed_dim: int = 192,
        depth: int = 6,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        decoder_embed_dim: int = 128,
        decoder_depth: int = 3,
        decoder_num_heads: int = 4,
        dropout: float = 0.0,
        mask_ratio: float = 0.75,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self.mask_ratio = mask_ratio

        self.patch_embed = PatchEmbedding3D(img_size, patch_size, in_channels, embed_dim)
        self.num_patches = self.patch_embed.num_patches
        self.encoder_pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim))
        self.encoder_pos_drop = nn.Dropout(dropout)
        self.encoder_blocks = nn.ModuleList(
            [TransformerBlock3D(embed_dim, num_heads, mlp_ratio, dropout) for _ in range(depth)]
        )
        self.encoder_norm = nn.LayerNorm(embed_dim)

        self.encoder_to_decoder = nn.Linear(embed_dim, decoder_embed_dim, bias=False)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, decoder_embed_dim))
        self.decoder_blocks = nn.ModuleList(
            [TransformerBlock3D(decoder_embed_dim, decoder_num_heads, mlp_ratio, dropout) for _ in range(decoder_depth)]
        )
        self.decoder_norm = nn.LayerNorm(decoder_embed_dim)
        patch_dim = in_channels * patch_size[0] * patch_size[1] * patch_size[2]
        self.decoder_pred = nn.Linear(decoder_embed_dim, patch_dim, bias=True)

        nn.init.trunc_normal_(self.encoder_pos_embed, std=0.02)
        nn.init.trunc_normal_(self.decoder_pos_embed, std=0.02)
        nn.init.trunc_normal_(self.mask_token, std=0.02)

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        b, c, d, h, w = x.shape
        pd, ph, pw = self.patch_size
        gd, gh, gw = d // pd, h // ph, w // pw
        x = x.reshape(b, c, gd, pd, gh, ph, gw, pw)
        x = x.permute(0, 2, 4, 6, 3, 5, 7, 1).contiguous()
        return x.reshape(b, gd * gh * gw, pd * ph * pw * c)

    def encode_support(self, x: torch.Tensor, valid: torch.Tensor, mask_ratio: float = 0.0):
        emb = self.patch_embed(x) + self.encoder_pos_embed
        counts = valid.sum(1)
        assert (counts >= 2).all()
        keep = (counts.float() * (1.0 - mask_ratio)).long().clamp_min(1)
        noise = torch.rand(valid.shape, device=x.device).masked_fill(~valid, 2.0)
        order = noise.argsort(1)
        k = int(keep.max())
        idx = order[:, :k]
        live = torch.arange(k, device=x.device)[None, :] < keep[:, None]
        z = self.encoder_pos_drop(emb.gather(1, idx[..., None].expand(-1, -1, emb.shape[-1])))
        for block in self.encoder_blocks:
            z = block_with_support(block, z, live)
        z = self.encoder_norm(z).masked_fill(~live[..., None], 0.0)
        return z, idx, live

    def pool_support(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        tokens, _, live = self.encode_support(x, valid, mask_ratio=0.0)
        return tokens.float().sum(1) / live.sum(1, keepdim=True).clamp_min(1)

    def forward(self, x: torch.Tensor, valid: torch.Tensor):
        z, idx, live = self.encode_support(x, valid, self.mask_ratio)
        z = self.encoder_to_decoder(z)
        full = self.mask_token.to(z.dtype).expand(x.shape[0], self.num_patches, -1).clone()
        masked = valid.clone()
        for i in range(len(x)):
            full[i, idx[i, live[i]]] = z[i, live[i]]
            masked[i, idx[i, live[i]]] = False
        full = full + self.decoder_pos_embed
        for block in self.decoder_blocks:
            full = block_with_support(block, full, valid)
        return self.decoder_pred(self.decoder_norm(full)), masked


class DistillationStudent(nn.Module):
    """LGE student initialized from Teacher-MAE final block + norm with heteroscedastic head."""

    def __init__(self, block: TransformerBlock3D, norm: nn.LayerNorm, channels: int = 192):
        super().__init__()
        self.block = copy.deepcopy(block)
        self.norm = copy.deepcopy(norm)
        self.head = nn.Linear(channels, 6)  # 3 horizon means + 3 horizon log-variances

    def forward(self, inputs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        values = self.norm(block_with_support(self.block, inputs, mask)).float()
        pooled = (values * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        return self.head(pooled)
