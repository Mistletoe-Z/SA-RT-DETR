"""Shared-R50, situation-aware routed RT-DETRv2 model."""

import re
import torch
import torch.nn as nn

from ...core import register
from .rtdetr_expert import RTDETRExpert

__all__ = ["SARoutedRTDETR"]


@register()
class SARoutedRTDETR(nn.Module):
    """Route each image to X, L, or M while sharing one PResNet-50."""

    __inject__ = [
        "backbone",
        "sa_router",
        "x_encoder",
        "x_decoder",
        "l_encoder",
        "l_decoder",
        "m_encoder",
        "m_decoder",
        "x_teacher_encoder",
        "x_teacher_decoder",
    ]
    route_names = ("x", "l", "m")

    def __init__(
        self,
        backbone,
        sa_router,
        x_encoder,
        x_decoder,
        l_encoder,
        l_decoder,
        m_encoder,
        m_decoder,
        x_teacher_encoder=None,
        x_teacher_decoder=None,
        freeze_backbone=False,
        freeze_sa_router=False,
        freeze_experts=False,
        router_only=False,
        training_route_mode="oracle",
        predicted_route_probability=0.0,
        trainable_parameter_patterns=None,
        trainable_class_rows=None,
        routed_num_classes=31,
        foreground_num_classes=25,
        forced_route_id=None,
    ):
        super().__init__()
        self.backbone = backbone
        self.sa_router = sa_router
        self.experts = nn.ModuleDict({
            "x": RTDETRExpert(x_encoder, x_decoder),
            "l": RTDETRExpert(l_encoder, l_decoder),
            "m": RTDETRExpert(m_encoder, m_decoder),
        })
        self.x_teacher = (
            RTDETRExpert(x_teacher_encoder, x_teacher_decoder)
            if x_teacher_encoder is not None and x_teacher_decoder is not None
            else None
        )
        self.routed_num_classes = int(routed_num_classes)
        self.foreground_num_classes = int(foreground_num_classes)
        self.forced_route_id = (
            None if forced_route_id is None else int(forced_route_id)
        )
        if self.forced_route_id is not None and not 0 <= self.forced_route_id < 3:
            raise ValueError("forced_route_id must be one of 0, 1, 2")
        if self.routed_num_classes < self.foreground_num_classes:
            raise ValueError("routed_num_classes must include foreground classes")
        if self.x_teacher is not None:
            self._set_trainable(self.x_teacher, False)
        valid_modes = {
            "router_only",
            "oracle",
            "soft_sample",
            "predicted",
            "mixed",
        }
        if training_route_mode not in valid_modes:
            raise ValueError(
                f"Unsupported training_route_mode={training_route_mode!r}"
            )
        if not 0.0 <= float(predicted_route_probability) <= 1.0:
            raise ValueError("predicted_route_probability must be in [0, 1]")
        self.training_route_mode = (
            "router_only" if router_only else training_route_mode
        )
        self.router_only = self.training_route_mode == "router_only"
        self.predicted_route_probability = float(
            predicted_route_probability
        )
        self._set_trainable(self.backbone, not freeze_backbone)
        self._set_trainable(self.sa_router, not freeze_sa_router)
        self._set_trainable(self.experts, not freeze_experts)
        self._apply_trainable_patterns(trainable_parameter_patterns)
        self._register_class_row_masks(trainable_class_rows)


    def _set_trainable(self, module, trainable):
        for parameter in module.parameters():
            parameter.requires_grad = trainable

    def _apply_trainable_patterns(self, patterns):
        if patterns is None:
            return
        if not patterns:
            raise ValueError("trainable_parameter_patterns cannot be empty")
        compiled = [re.compile(pattern) for pattern in patterns]
        matched = []
        for name, parameter in self.named_parameters():
            parameter.requires_grad = any(
                pattern.search(name) is not None for pattern in compiled
            )
            if parameter.requires_grad:
                matched.append(name)
        if not matched:
            raise ValueError(
                "trainable_parameter_patterns did not match any parameters"
            )

    def _register_class_row_masks(self, rows):
        if rows is None:
            return
        rows = tuple(sorted({int(row) for row in rows}))
        if not rows or any(row < 0 for row in rows):
            raise ValueError("trainable_class_rows must contain non-negative ids")
        suffixes = (
            "enc_score_head.weight",
            "enc_score_head.bias",
            "denoising_class_embed.weight",
        )
        matched = []
        for name, parameter in self.named_parameters():
            is_score_head = (
                name.endswith(suffixes)
                or ".dec_score_head." in name
            )
            if not is_score_head or not parameter.requires_grad:
                continue
            if parameter.ndim not in (1, 2):
                raise ValueError(f"Unsupported class-row tensor {name}")
            if max(rows) >= parameter.shape[0]:
                raise ValueError(
                    f"Class row {max(rows)} exceeds {name} shape "
                    f"{tuple(parameter.shape)}"
                )
            mask = parameter.new_zeros((parameter.shape[0],))
            mask[list(rows)] = 1
            if "denoising_class_embed" in name:
                mask[-1] = 0
            view_shape = (parameter.shape[0],) + (1,) * (parameter.ndim - 1)
            parameter.register_hook(
                lambda gradient, row_mask=mask.reshape(view_shape):
                gradient * row_mask.to(device=gradient.device, dtype=gradient.dtype)
            )
            matched.append(name)
        if not matched:
            raise ValueError(
                "trainable_class_rows did not find a trainable class tensor"
            )

    @staticmethod
    def _target_routes(targets, device):
        if targets is None:
            raise ValueError("Training SARoutedRTDETR requires targets")
        missing = [i for i, target in enumerate(targets) if "sa_label" not in target]
        if missing:
            raise KeyError(f"targets missing sa_label at batch indices {missing}")
        routes = torch.stack([
            torch.as_tensor(target["sa_label"], device=device).reshape(())
            for target in targets
        ]).long()
        if ((routes < 0) | (routes > 2)).any():
            raise ValueError(f"sa_label must be in [0, 2], got {routes.tolist()}")
        return routes

    @staticmethod
    def _soft_targets(targets, device):
        if targets is None:
            raise ValueError("Soft SA routing requires targets")
        missing = [
            index
            for index, target in enumerate(targets)
            if "sa_soft_label" not in target
        ]
        if missing:
            raise KeyError(
                f"targets missing sa_soft_label at batch indices {missing}"
            )
        probabilities = torch.stack([
            torch.as_tensor(
                target["sa_soft_label"], device=device, dtype=torch.float32
            ).reshape(3)
            for target in targets
        ])
        if (probabilities < 0).any() or not torch.allclose(
            probabilities.sum(dim=1),
            torch.ones(len(targets), device=device),
            atol=1e-6,
        ):
            raise ValueError("Invalid sa_soft_label probabilities")
        return probabilities

    def _training_routes(self, targets, sa_result, device):
        mode = self.training_route_mode
        predicted = sa_result["route_ids"]
        if mode == "router_only":
            return predicted
        if mode == "oracle":
            return self._target_routes(targets, device)
        probabilities = self._soft_targets(targets, device)
        sampled = torch.multinomial(probabilities, num_samples=1).squeeze(1)
        if mode == "soft_sample":
            return sampled
        if mode == "predicted":
            return predicted
        if mode == "mixed":
            use_predicted = (
                torch.rand(len(predicted), device=device)
                < self.predicted_route_probability
            )
            return torch.where(use_predicted, predicted, sampled)
        raise RuntimeError(f"Unhandled training route mode {mode!r}")

    @staticmethod
    def _select_features(features, indices):
        return [feature.index_select(0, indices) for feature in features]

    def _run_routed_experts(self, features, targets, route_ids):
        expert_outputs = {}
        for route_id, name in enumerate(self.route_names):
            indices = torch.nonzero(route_ids == route_id, as_tuple=True)[0]
            if indices.numel() == 0:
                continue
            selected_features = self._select_features(features, indices)
            selected_targets = None
            if targets is not None:
                selected_targets = [targets[index] for index in indices.tolist()]
            expert_outputs[name] = {
                "indices": indices,
                "outputs": self.experts[name](selected_features, selected_targets),
            }
            if name == "x" and self.training and self.x_teacher is not None:
                self.x_teacher.eval()
                with torch.no_grad():
                    expert_outputs[name]["teacher_outputs"] = self.x_teacher(
                        selected_features, selected_targets
                    )
        return expert_outputs

    def _scatter_eval_outputs(self, expert_outputs, batch_size):
        first = next(iter(expert_outputs.values()))["outputs"]
        logits = first["pred_logits"].new_full(
            (batch_size, first["pred_logits"].shape[1], self.routed_num_classes),
            -1.0e8,
        )
        boxes = first["pred_boxes"].new_empty(
            (batch_size,) + tuple(first["pred_boxes"].shape[1:])
        )
        for routed in expert_outputs.values():
            indices = routed["indices"]
            routed_logits = routed["outputs"]["pred_logits"]
            if routed_logits.shape[-1] > self.routed_num_classes:
                raise ValueError("Expert emitted more classes than routed output")
            padded = logits.new_full(
                (routed_logits.shape[0], routed_logits.shape[1], self.routed_num_classes),
                -1.0e8,
            )
            padded[..., :routed_logits.shape[-1]] = routed_logits
            logits.index_copy_(0, indices, padded)
            boxes.index_copy_(0, indices, routed["outputs"]["pred_boxes"])
        return {"pred_logits": logits, "pred_boxes": boxes}

    def forward(self, images, targets=None):
        features = self.backbone(images)
        if len(features) != 3:
            raise ValueError(f"Expected PResNet outputs [S3,S4,S5], got {len(features)} levels")
        if self.forced_route_id is None:
            sa_result = self.sa_router(features[-1])
            route_ids = (
                self._training_routes(targets, sa_result, images.device)
                if self.training else sa_result["route_ids"]
            )
        else:
            batch_size = images.shape[0]
            route_ids = torch.full(
                (batch_size,), self.forced_route_id,
                dtype=torch.long, device=images.device,
            )
            logits = features[-1].new_full((batch_size, 3), -1.0e8)
            logits[:, self.forced_route_id] = 0.0
            sa_result = {
                "logits": logits,
                "probs": torch.nn.functional.one_hot(
                    route_ids, num_classes=3
                ).to(dtype=features[-1].dtype),
                "route_ids": route_ids,
            }
        expert_outputs = {}
        if not (self.training and self.router_only):
            expert_outputs = self._run_routed_experts(
                features, targets, route_ids
            )

        if self.training:
            return {
                "sa_logits": sa_result["logits"],
                "sa_probs": sa_result["probs"],
                "route_ids": route_ids,
                "expert_outputs": expert_outputs,
            }

        outputs = self._scatter_eval_outputs(expert_outputs, images.shape[0])
        outputs.update({
            "sa_logits": sa_result["logits"],
            "sa_probs": sa_result["probs"],
            "route_ids": route_ids,
        })
        return outputs

    def deploy(self):
        self.eval()
        for module in self.modules():
            if module is not self and hasattr(module, "convert_to_deploy"):
                module.convert_to_deploy()
        return self
