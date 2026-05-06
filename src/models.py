from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn


class PatchEmbedding(nn.Module):
    def __init__(self, image_size: int, patch_size: int, in_channels: int, embed_dim: int) -> None:
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError(f"image_size={image_size} must be divisible by patch_size={patch_size}")
        self.image_size = image_size
        self.patch_size = patch_size
        self.grid_size = image_size // patch_size
        self.num_patches = self.grid_size ** 2
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W]
        x = self.proj(x)                  # [B, D, H/P, W/P]
        x = x.flatten(2).transpose(1, 2)  # [B, N, D]
        return x


def _rotate_pairs(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply 2D rotations to the last dimension, interpreted as adjacent pairs."""
    orig_shape = x.shape
    x = x.reshape(*orig_shape[:-1], -1, 2)
    x1 = x[..., 0]
    x2 = x[..., 1]
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.reshape(orig_shape)


def _grid_positions(grid_size: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    yy, xx = torch.meshgrid(
        torch.arange(grid_size, device=device, dtype=dtype),
        torch.arange(grid_size, device=device, dtype=dtype),
        indexing="ij",
    )
    # Normalize slightly so Cayley / circulant exponentials are numerically conservative.
    # Relative ordering is unchanged; the implementation remains separable by token position.
    denom = max(grid_size - 1, 1)
    return xx.reshape(-1) / denom, yy.reshape(-1) / denom


def apply_2d_rope(q: torch.Tensor, k: torch.Tensor, grid_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply a lightweight 2D rotary positional encoding to image patch tokens.

    q, k: [B, H, N, Dh]. Token 0 is the class token and is left unchanged.
    The remaining N-1 tokens are assumed to be a flattened grid of size grid_size x grid_size.
    """
    b, h, n, head_dim = q.shape
    num_patches = grid_size * grid_size
    if n != num_patches + 1:
        raise ValueError(f"Expected {num_patches + 1} tokens including cls token, got {n}")
    if head_dim % 4 != 0:
        raise ValueError("2D RoPE requires head_dim divisible by 4. Use embed_dim divisible by 4*num_heads.")

    q_out = q.clone()
    k_out = k.clone()

    half = head_dim // 2
    pair_dim = half // 2
    device = q.device
    dtype = q.dtype

    x_pos, y_pos = _grid_positions(grid_size, device, dtype)
    # Use the standard geometric frequency schedule.
    inv_freq = 1.0 / (10000 ** (torch.arange(pair_dim, device=device, dtype=dtype) / max(pair_dim, 1)))

    angles_x = x_pos[:, None] * inv_freq[None, :]
    angles_y = y_pos[:, None] * inv_freq[None, :]
    cos_x = angles_x.cos()[None, None, :, :]
    sin_x = angles_x.sin()[None, None, :, :]
    cos_y = angles_y.cos()[None, None, :, :]
    sin_y = angles_y.sin()[None, None, :, :]

    q_patch = q[:, :, 1:, :]
    k_patch = k[:, :, 1:, :]

    q_out[:, :, 1:, :half] = _rotate_pairs(q_patch[..., :half], cos_x, sin_x)
    q_out[:, :, 1:, half:] = _rotate_pairs(q_patch[..., half:], cos_y, sin_y)
    k_out[:, :, 1:, :half] = _rotate_pairs(k_patch[..., :half], cos_x, sin_x)
    k_out[:, :, 1:, half:] = _rotate_pairs(k_patch[..., half:], cos_y, sin_y)
    return q_out, k_out


class CayleyStringPositionEncoding(nn.Module):
    """Practical Cayley-STRING-style positional encoding for 2D image patches.

    For each attention head, this learns an orthogonal change of basis P via the
    Cayley transform of a skew-symmetric matrix A, then applies 2D RoPE in that
    learned basis and maps back. In row-vector convention:

        x -> x P -> RoPE2D(x P) -> RoPE2D(x P) P^T

    This implements the project-relevant Cayley-STRING idea in a compact ViT.
    """

    def __init__(self, num_heads: int, head_dim: int, init_scale: float = 0.01) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.raw_skew = nn.Parameter(init_scale * torch.randn(num_heads, head_dim, head_dim))

    def _orthogonal_basis(self) -> torch.Tensor:
        # A is skew-symmetric. The Cayley transform produces an orthogonal matrix
        # when I + A is nonsingular. Small initialization keeps this stable.
        a = self.raw_skew - self.raw_skew.transpose(-1, -2)
        eye = torch.eye(self.head_dim, device=a.device, dtype=a.dtype).expand(self.num_heads, -1, -1)
        # P = (I + A)^(-1) (I - A). This is orthogonal for skew A.
        p = torch.linalg.solve(eye + a, eye - a)
        return p

    def _apply_basis(self, x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        # x: [B, H, N, Dh], p: [H, Dh, Dh]
        return torch.einsum("bhnd,hde->bhne", x, p)

    def forward(self, q: torch.Tensor, k: torch.Tensor, grid_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        p = self._orthogonal_basis()
        q_basis = self._apply_basis(q, p)
        k_basis = self._apply_basis(k, p)
        q_rot, k_rot = apply_2d_rope(q_basis, k_basis, grid_size)
        # Map back with P^T in row-vector convention.
        p_t = p.transpose(-1, -2)
        q_out = self._apply_basis(q_rot, p_t)
        k_out = self._apply_basis(k_rot, p_t)
        return q_out, k_out


class CirculantStringPositionEncoding(nn.Module):
    """Stable Circulant-STRING-style positional encoding for 2D image patches.

    This implementation uses the real block-diagonal form of a skew-circulant
    generator in the Fourier basis. Each head learns position-dependent angular
    frequencies for the x and y axes. For a patch coordinate (x, y), q/k channels
    are rotated by angles x * theta_x + y * theta_y.

    This avoids complex FFT operations in the training loop while preserving the
    intended circulant-generator structure: learnable commuting position maps,
    pairwise norm-preserving rotations, and O(ND) application cost.
    """

    def __init__(self, num_heads: int, head_dim: int, init_scale: float = 0.02) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("head_dim must be even for circulant-style pair rotations")
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.num_pairs = head_dim // 2
        self.theta_x = nn.Parameter(init_scale * torch.randn(num_heads, self.num_pairs))
        self.theta_y = nn.Parameter(init_scale * torch.randn(num_heads, self.num_pairs))

    def _apply_circulant(self, x: torch.Tensor, grid_size: int) -> torch.Tensor:
        # x: [B, H, N, Dh], with the class token at index 0.
        # Do not name this method _apply: nn.Module._apply(fn) is internally
        # used by model.to(device), and overriding it with a different signature
        # breaks CUDA/CPU device transfers.
        b, h, n, d = x.shape
        num_patches = grid_size * grid_size
        if n != num_patches + 1:
            raise ValueError(f"Expected {num_patches + 1} tokens including cls token, got {n}")

        cls = x[:, :, :1, :]
        patches = x[:, :, 1:, :]
        dtype = patches.dtype
        device = patches.device
        x_pos, y_pos = _grid_positions(grid_size, device, dtype)

        # [H, P, D/2]
        angles = (
            x_pos[None, :, None] * self.theta_x[:, None, :].to(dtype=dtype)
            + y_pos[None, :, None] * self.theta_y[:, None, :].to(dtype=dtype)
        )
        cos = torch.cos(angles)[None, :, :, :]
        sin = torch.sin(angles)[None, :, :, :]

        even = patches[..., 0::2]
        odd = patches[..., 1::2]
        rot_even = even * cos - odd * sin
        rot_odd = even * sin + odd * cos
        rotated = torch.empty_like(patches)
        rotated[..., 0::2] = rot_even
        rotated[..., 1::2] = rot_odd
        return torch.cat([cls, rotated], dim=2)

    def forward(self, q: torch.Tensor, k: torch.Tensor, grid_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self._apply_circulant(q, grid_size), self._apply_circulant(k, grid_size)

class SoftmaxSelfAttention(nn.Module):
    """Standard quadratic multi-head self-attention."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        attn_dropout: float = 0.0,
        proj_dropout: float = 0.0,
        pos_encoding: str = "learned",
        grid_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.pos_encoding = pos_encoding
        self.grid_size = grid_size
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.attn_drop = nn.Dropout(attn_dropout)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.proj_drop = nn.Dropout(proj_dropout)

        if pos_encoding == "cayley_string":
            self.string_pe = CayleyStringPositionEncoding(num_heads, self.head_dim)
        elif pos_encoding == "circulant_string":
            self.string_pe = CirculantStringPositionEncoding(num_heads, self.head_dim)
        else:
            self.string_pe = None

    def _apply_positional_qk(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.pos_encoding in {"rope2d", "cayley_string", "circulant_string"}:
            if self.grid_size is None:
                raise ValueError("grid_size is required for 2D positional q/k encoding")
            if self.pos_encoding == "rope2d":
                return apply_2d_rope(q, k, self.grid_size)
            assert self.string_pe is not None
            return self.string_pe(q, k, self.grid_size)
        return q, k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q, k = self._apply_positional_qk(q, k)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        out = attn @ v
        out = out.transpose(1, 2).reshape(b, n, d)
        out = self.proj(out)
        return self.proj_drop(out)


class PerformerSelfAttention(nn.Module):
    """Performer-style FAVOR+ linear attention approximation."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        num_features: int = 64,
        proj_dropout: float = 0.0,
        redraw_projection: bool = False,
        eps: float = 1e-6,
        pos_encoding: str = "learned",
        grid_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.num_features = num_features
        self.redraw_projection = redraw_projection
        self.eps = eps
        self.pos_encoding = pos_encoding
        self.grid_size = grid_size
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.proj_drop = nn.Dropout(proj_dropout)

        projection = torch.randn(num_heads, self.head_dim, num_features)
        self.register_buffer("projection_matrix", projection, persistent=False)

        if pos_encoding == "cayley_string":
            self.string_pe = CayleyStringPositionEncoding(num_heads, self.head_dim)
        elif pos_encoding == "circulant_string":
            self.string_pe = CirculantStringPositionEncoding(num_heads, self.head_dim)
        else:
            self.string_pe = None

    @torch.no_grad()
    def redraw_projection_matrix(self) -> None:
        self.projection_matrix.normal_()

    def _apply_positional_qk(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.pos_encoding in {"rope2d", "cayley_string", "circulant_string"}:
            if self.grid_size is None:
                raise ValueError("grid_size is required for 2D positional q/k encoding")
            if self.pos_encoding == "rope2d":
                return apply_2d_rope(q, k, self.grid_size)
            assert self.string_pe is not None
            return self.string_pe(q, k, self.grid_size)
        return q, k

    def _positive_random_features(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, H, N, Dh]
        x = x * (self.head_dim ** -0.25)
        x_proj = torch.einsum("bhnd,hdm->bhnm", x, self.projection_matrix)
        x_norm = (x.pow(2).sum(dim=-1, keepdim=True)) / 2.0
        x_proj = x_proj - x_proj.amax(dim=-1, keepdim=True)
        features = torch.exp(x_proj - x_norm) / math.sqrt(self.num_features)
        return features + self.eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and self.redraw_projection:
            self.redraw_projection_matrix()

        b, n, d = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q, k = self._apply_positional_qk(q, k)

        q_phi = self._positive_random_features(q)
        k_phi = self._positive_random_features(k)

        kv = torch.einsum("bhnm,bhnd->bhmd", k_phi, v)
        k_sum = k_phi.sum(dim=2)
        denom = torch.einsum("bhnm,bhm->bhn", q_phi, k_sum).clamp_min(self.eps)
        out = torch.einsum("bhnm,bhmd,bhn->bhnd", q_phi, kv, 1.0 / denom)

        out = out.transpose(1, 2).reshape(b, n, d)
        out = self.proj(out)
        return self.proj_drop(out)


class MLP(nn.Module):
    def __init__(self, embed_dim: int, mlp_ratio: float, dropout: float) -> None:
        super().__init__()
        hidden_dim = int(embed_dim * mlp_ratio)
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float,
        dropout: float,
        attention_type: str,
        performer_features: int,
        pos_encoding: str,
        grid_size: int,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        if attention_type == "softmax":
            self.attn = SoftmaxSelfAttention(
                embed_dim,
                num_heads,
                proj_dropout=dropout,
                pos_encoding=pos_encoding,
                grid_size=grid_size,
            )
        elif attention_type == "performer":
            self.attn = PerformerSelfAttention(
                embed_dim,
                num_heads,
                num_features=performer_features,
                proj_dropout=dropout,
                pos_encoding=pos_encoding,
                grid_size=grid_size,
            )
        else:
            raise ValueError("attention_type must be 'softmax' or 'performer'")
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, mlp_ratio, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class TinyViT(nn.Module):
    def __init__(
        self,
        image_size: int,
        patch_size: int,
        in_channels: int,
        num_classes: int,
        embed_dim: int = 128,
        depth: int = 4,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
        attention_type: str = "softmax",
        performer_features: int = 64,
        pos_encoding: str = "learned",
    ) -> None:
        super().__init__()
        valid_pos = {"learned", "none", "rope2d", "cayley_string", "circulant_string"}
        if pos_encoding not in valid_pos:
            raise ValueError(f"pos_encoding must be one of {sorted(valid_pos)}")
        self.pos_encoding = pos_encoding
        self.patch_embed = PatchEmbedding(image_size, patch_size, in_channels, embed_dim)
        num_tokens = self.patch_embed.num_patches + 1
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        if pos_encoding == "learned":
            self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, embed_dim))
        else:
            self.register_parameter("pos_embed", None)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.Sequential(*[
            TransformerBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                attention_type=attention_type,
                performer_features=performer_features,
                pos_encoding=pos_encoding,
                grid_size=self.patch_embed.grid_size,
            )
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        if self.pos_embed is not None:
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        x = self.patch_embed(x)
        cls = self.cls_token.expand(b, -1, -1)
        x = torch.cat([cls, x], dim=1)
        if self.pos_embed is not None:
            x = x + self.pos_embed
        x = self.dropout(x)
        x = self.blocks(x)
        x = self.norm(x)
        return self.head(x[:, 0])
