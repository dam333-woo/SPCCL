"""Convert a set of text prototypes into prompts for every visual layer."""

import torch
from torch import nn


PROMPT_MODES = ("linear", "attention", "attention_layer")


class PrototypePromptGenerator(nn.Module):
    """One generator per modality; projection/attention weights are shared by layers.

    Input: [number_of_valid_centers, center_dim].
    Output: [num_layers, num_prompts, prompt_dim].
    Attention queries have a fixed size independent of the valid center count.
    No image batch dimension is required: centers come from class text features.
    """

    def __init__(self, center_dim, prompt_dim, num_prompts, num_layers,
                 num_heads=8, mode="attention_layer"):
        super().__init__()
        if mode not in PROMPT_MODES:
            raise ValueError("Unknown prototype prompt mode: {}".format(mode))
        if min(center_dim, prompt_dim, num_prompts, num_layers) <= 0:
            raise ValueError("Dimensions, prompt count and layer count must be positive")
        if num_heads <= 0 or prompt_dim % num_heads:
            raise ValueError("prompt_dim must be divisible by num_heads")
        self.mode = mode
        self.center_dim = center_dim
        self.prompt_dim = prompt_dim
        self.num_prompts = num_prompts
        self.num_layers = num_layers

        if mode == "linear":
            self.projection = nn.Linear(center_dim, prompt_dim, bias=False)
            nn.init.normal_(self.projection.weight, std=0.02)
        else:
            self.shared_query = nn.Parameter(torch.empty(num_prompts, prompt_dim))
            nn.init.normal_(self.shared_query, std=0.02)
            self.layer_embedding = None
            if mode == "attention_layer":
                self.layer_embedding = nn.Embedding(num_layers, prompt_dim)
                nn.init.normal_(self.layer_embedding.weight, std=0.02)
            self.query_norm = nn.LayerNorm(prompt_dim)
            self.center_norm = nn.LayerNorm(center_dim)
            self.attention = nn.MultiheadAttention(
                embed_dim=prompt_dim, num_heads=num_heads,
                kdim=center_dim, vdim=center_dim,
                dropout=0.0, batch_first=True,
            )

    def forward(self, centers):
        if centers.dim() != 2 or centers.shape[1] != self.center_dim:
            raise ValueError("Expected centers with shape [K, {}]".format(self.center_dim))
        if centers.shape[0] == 0:
            raise ValueError("At least one valid cluster center is required")
        reference = next(self.parameters())
        centers = centers.to(device=reference.device, dtype=reference.dtype)

        if self.mode == "linear":
            if centers.shape[0] > self.num_prompts:
                raise ValueError("Linear mode cannot map more centers than prompt slots")
            prompts = self.projection(centers)
            if prompts.shape[0] < self.num_prompts:
                padding = prompts.new_zeros(self.num_prompts - prompts.shape[0], self.prompt_dim)
                prompts = torch.cat([prompts, padding], dim=0)
            return prompts.unsqueeze(0).expand(self.num_layers, -1, -1)

        query = self.shared_query.unsqueeze(0).expand(self.num_layers, -1, -1)
        if self.layer_embedding is not None:
            query = query + self.layer_embedding.weight[:, None, :]

        # Treat layers as an independent batch: no attention across layers.
        # Only valid centers are supplied; zero padding cannot absorb attention.
        memory = self.center_norm(centers).unsqueeze(0).expand(self.num_layers, -1, -1)
        update, _ = self.attention(
            self.query_norm(query), memory, memory, need_weights=False,
        )
        return query + update
