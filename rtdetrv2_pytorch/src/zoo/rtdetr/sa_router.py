"""Situation-aware routing modules for RT-DETR experts."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...core import register

__all__ = ["SARouter"]


class ASAMSoft(nn.Module):
    """Produce differentiable pixel-level assignment probabilities."""

    def __init__(self, in_channels, num_routes):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, num_routes, kernel_size=5, padding=2)

    def forward(self, features):
        logits = self.conv(features)
        return logits, F.softmax(logits, dim=1)


class DGFUMSoft(nn.Module):
    """Update semantic nodes and project them back with soft assignments."""

    def __init__(self, in_channels, num_routes, gamma=1.0, eps=1e-6):
        super().__init__()
        self.gamma = gamma
        self.eps = eps
        self.mahalanobis_transform = nn.Linear(in_channels, in_channels, bias=False)

    def forward(self, features, probabilities):
        batch_size, channels, height, width = features.shape
        features_flat = features.flatten(2)
        probabilities_flat = probabilities.flatten(2)
        denominator = probabilities_flat.sum(dim=2).clamp_min(self.eps)
        nodes = torch.einsum(
            "bkn,bcn->bkc", probabilities_flat, features_flat
        ) / denominator.unsqueeze(-1)
        nodes = self.mahalanobis_transform(nodes)

        # cdist is not implemented for every low-precision/device combination.
        distances = torch.cdist(nodes.float(), nodes.float(), p=2).square()
        graph = F.softmax(-self.gamma * distances, dim=-1).to(nodes.dtype)
        updated_nodes = torch.bmm(graph, nodes)
        updated = torch.einsum(
            "bkc,bkn->bcn", updated_nodes, probabilities_flat
        )
        return updated.reshape(batch_size, channels, height, width)


class SceneDecisionModule(nn.Module):
    def __init__(self, in_channels, num_routes):
        super().__init__()
        self.classifier = nn.Conv2d(in_channels, num_routes, kernel_size=1)
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, features):
        return self.pool(self.classifier(features)).flatten(1)


@register()
class SARouter(nn.Module):
    """Route S5 features to a configured number of experts."""

    def __init__(self, in_channels=2048, num_routes=3, gamma=1.0):
        super().__init__()
        if int(num_routes) < 2:
            raise ValueError(f"SA-RT-DETR requires at least 2 routes, got {num_routes}")
        self.in_channels = in_channels
        self.num_routes = num_routes
        self.asam = ASAMSoft(in_channels, num_routes)
        self.dgfum = DGFUMSoft(in_channels, num_routes, gamma=gamma)
        self.sdm = SceneDecisionModule(in_channels, num_routes)

    def forward(self, features, return_pixel_probs=False):
        if features.ndim != 4 or features.shape[1] != self.in_channels:
            raise ValueError(
                "SARouter expected S5 shaped [B, "
                f"{self.in_channels}, H, W], got {tuple(features.shape)}"
            )
        _, pixel_probabilities = self.asam(features)
        updated_features = self.dgfum(features, pixel_probabilities)
        logits = self.sdm(updated_features)
        probabilities = F.softmax(logits, dim=1)
        result = {
            "logits": logits,
            "probs": probabilities,
            "route_ids": probabilities.argmax(dim=1),
        }
        if return_pixel_probs:
            result["pixel_probs"] = pixel_probabilities
        return result
