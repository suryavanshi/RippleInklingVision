# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Native Inkling2 image encoder with independent per-image SDPA attention.

The tensor contracts follow the released Inkling-2-Small checkpoint configuration.
This implementation uses ordinary Torch modules and SDPA, preserving the released
weight names for bounded checkpoint loading.
"""

import torch
import torch.nn.functional as F
from torch import nn

from types import SimpleNamespace as Inkling2VisionConfig


class Inkling2VisionEmbeddings(nn.Module):
    """Native patch projection, interpolated positions and a learned class token."""

    def __init__(self, config: Inkling2VisionConfig, *, dtype: torch.dtype) -> None:
        super().__init__()
        self.grid_size = config.posemb_grid_size
        width = config.hidden_size
        self.patch_embedding = nn.Linear(3 * config.native_patch_size**2, width, bias=False, dtype=dtype)
        self.position_embedding = nn.Parameter(torch.empty(config.posemb_grid_size**2, width, dtype=dtype))
        self.class_embedding = nn.Parameter(torch.empty(width, dtype=dtype))
        self.cls_position_embedding = nn.Parameter(torch.empty(width, dtype=dtype))

    def forward(self, pixels: torch.Tensor, *, height: int, width: int) -> torch.Tensor:
        """Embed one image's native patches and add interpolated positions.

        Args:
            pixels: Tensor of shape [height * width, native_patch_size ** 2 * 3]. Rows follow
                the native patch grid in row-major order; each row flattens patch height,
                patch width and RGB channels, in that order. Its device and dtype must match
                the patch projection.
            height: Native patch rows of the image.
            width: Native patch columns of the image.

        Returns:
            New [1 + height * width, hidden] tokens in the projection dtype, with the class
            token first; the input is unchanged.
        """
        grid = self.position_embedding.reshape(self.grid_size, self.grid_size, -1)
        axes = []
        for size in (height, width):
            centers = (torch.arange(size, device=pixels.device, dtype=torch.float32) + 0.5) * self.grid_size / size
            samples = torch.arange(self.grid_size, device=pixels.device, dtype=torch.float32) + 0.5
            weights = (1 - (centers[:, None] - samples).abs()).clamp_min(0)
            axes.append(weights / weights.sum(-1, keepdim=True))
        positions = torch.einsum("hi,wj,ijd->hwd", axes[0], axes[1], grid.float()).flatten(0, 1).to(grid.dtype)
        hidden = self.patch_embedding(pixels) + positions
        return torch.cat(((self.class_embedding + self.cls_position_embedding)[None], hidden))


class Inkling2VisionAttention(nn.Module):
    """Full attention with separate horizontal and vertical rotary coordinates."""

    def __init__(self, config: Inkling2VisionConfig, *, dtype: torch.dtype) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // self.num_heads
        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, dtype=dtype)
        self.k_proj = nn.Linear(config.hidden_size, config.hidden_size, dtype=dtype)
        self.v_proj = nn.Linear(config.hidden_size, config.hidden_size, dtype=dtype)
        self.out_proj = nn.Linear(config.hidden_size, config.hidden_size, dtype=dtype)

    def forward(self, hidden: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Attend over one image, including CLS; never mix different images.

        Args:
            hidden: Compute-dtype [tokens, hidden] features.
            positions: Integer [tokens, 2] (y, x) coordinates; CLS uses zero.

        Returns:
            Projected features with the same shape and dtype as hidden.
        """
        shape = (hidden.shape[0], self.num_heads, self.head_dim)
        q, k, v = (projection(hidden).reshape(shape) for projection in (self.q_proj, self.k_proj, self.v_proj))
        frequency = 10000 ** (
            -torch.arange(0, self.head_dim, 4, device=hidden.device, dtype=torch.float32) / self.head_dim
        )
        angles = torch.cat((positions[:, 1, None] * frequency, positions[:, 0, None] * frequency), -1)
        cos, sin = angles.cos()[:, None], angles.sin()[:, None]
        rotated = []
        for value in (q, k):
            even, odd = value.float().reshape(*shape[:-1], -1, 2).unbind(-1)
            rotated.append(
                torch.stack((even * cos - odd * sin, even * sin + odd * cos), -1).flatten(-2).to(value.dtype)
            )
        attended = (
            F.scaled_dot_product_attention(
                rotated[0].transpose(0, 1)[None],
                rotated[1].transpose(0, 1)[None],
                v.transpose(0, 1)[None],
                dropout_p=0.0,
                is_causal=False,
            )
            .squeeze(0)
            .transpose(0, 1)
            .reshape(hidden.shape)
        )
        return self.out_proj(attended)


class Inkling2VisionMLP(nn.Module):
    """The image encoder's ordinary GELU feed-forward block."""

    def __init__(self, config: Inkling2VisionConfig, *, dtype: torch.dtype) -> None:
        super().__init__()
        self.c_fc = nn.Linear(config.hidden_size, int(config.hidden_size * config.mlp_ratio), dtype=dtype)
        self.c_proj = nn.Linear(int(config.hidden_size * config.mlp_ratio), config.hidden_size, dtype=dtype)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """Apply the GELU feed-forward block.

        Args:
            hidden: [tokens, hidden] features in the block's dtype.

        Returns:
            New [tokens, hidden] features; the input is unchanged.
        """
        return self.c_proj(F.gelu(self.c_fc(hidden)))


class Inkling2VisionLayerScale(nn.Module):
    """Learned channel scale on a vision residual branch."""

    def __init__(self, width: int, *, dtype: torch.dtype) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(width, dtype=dtype))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """Scale a residual branch per channel.

        Args:
            hidden: [tokens, hidden] branch output.

        Returns:
            New [tokens, hidden] features, each channel multiplied by the learned [hidden]
            vector; the input is unchanged.
        """
        return hidden * self.gamma


class Inkling2VisionLayer(nn.Module):
    """Pre-LayerNorm attention and GELU branches with learned LayerScale."""

    def __init__(self, config: Inkling2VisionConfig, *, dtype: torch.dtype) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps, dtype=dtype)
        self.ln_2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps, dtype=dtype)
        self.self_attn = Inkling2VisionAttention(config, dtype=dtype)
        self.mlp = Inkling2VisionMLP(config, dtype=dtype)
        self.ls_1 = Inkling2VisionLayerScale(config.hidden_size, dtype=dtype)
        self.ls_2 = Inkling2VisionLayerScale(config.hidden_size, dtype=dtype)

    def forward(self, hidden: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Apply one pre-LayerNorm attention and feed-forward block.

        Args:
            hidden: [tokens, hidden] features of one image, class token first.
            positions: Integer [tokens, 2] (y, x) patch coordinates; the class token uses zero.

        Returns:
            New [tokens, hidden] features; the inputs are unchanged.
        """
        hidden = hidden + self.ls_1(self.self_attn(self.ln_1(hidden), positions))
        return hidden + self.ls_2(self.mlp(self.ln_2(hidden)))


class Inkling2VisionBackbone(nn.Module):
    """Image transformer before spatial merging and text projection."""

    def __init__(self, config: Inkling2VisionConfig, *, dtype: torch.dtype) -> None:
        super().__init__()
        self.embeddings = Inkling2VisionEmbeddings(config, dtype=dtype)
        self.ln_pre = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps, dtype=dtype)
        self.layers = nn.ModuleList([Inkling2VisionLayer(config, dtype=dtype) for _ in range(config.num_hidden_layers)])

    def forward(self, pixels: torch.Tensor, *, height: int, width: int) -> torch.Tensor:
        """Encode one image's native patches.

        Args:
            pixels: [height * width, native_patch_size ** 2 * 3] rows in native row-major
                patch order, as consumed by the embeddings.
            height: Native patch rows of the image.
            width: Native patch columns of the image.

        Returns:
            New [height * width, hidden] features in the same row-major patch order, without
            the class token; the input is unchanged.
        """
        indices = torch.arange(height * width, device=pixels.device)
        spatial = torch.stack((indices // width + 1, indices % width + 1), -1)
        positions = torch.cat((spatial.new_zeros((1, 2)), spatial))
        hidden = self.ln_pre(self.embeddings(pixels, height=height, width=width))
        for layer in self.layers:
            hidden = layer(hidden, positions)
        return hidden[1:]


# Vision-backbone-only excerpt from NVIDIA NeMo AutoModel.
# Source: https://raw.githubusercontent.com/NVIDIA-NeMo/Automodel/451b5900477226a21c4a7461b29874a64b4fc293/nemo_automodel/components/models/inkling2/vision.py
# Changes: omitted decoder adapter/distributed code; config type alias uses SimpleNamespace.
