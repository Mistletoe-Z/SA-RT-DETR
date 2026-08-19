"""Pure-PyTorch rotated-box primitives used by the O2-X expert.

The formulas follow the O2-RTDETR implementation in ai4rs (commit e018cb4)
without importing MMDetection/MMRotate at runtime.  Boxes are normalized
``(cx, cy, w, h, angle/pi)`` unless a function explicitly says radians.
"""

import math

import torch


def normalized_rbox_to_radians(boxes):
    out = boxes.clone()
    out[..., 4] = out[..., 4] * math.pi
    return out


def rbox_to_corners(boxes):
    """Convert (..., 5) cxcywha boxes (angle in radians) to (..., 4, 2)."""
    center = boxes[..., None, :2]
    half = boxes[..., 2:4].clamp_min(1e-7) * 0.5
    template = boxes.new_tensor([
        [-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]
    ])
    local = template * half[..., None, :]
    angle = boxes[..., 4]
    cosine, sine = angle.cos(), angle.sin()
    rotation = torch.stack((cosine, -sine, sine, cosine), dim=-1)
    rotation = rotation.reshape(boxes.shape[:-1] + (2, 2))
    return torch.matmul(local, rotation.transpose(-1, -2)) + center


def rbox_to_hbox_cxcywh(boxes):
    """Axis-aligned envelope of normalized cxcywha boxes."""
    radians = normalized_rbox_to_radians(boxes)
    angle = radians[..., 4]
    cosine, sine = angle.cos().abs(), angle.sin().abs()
    width = radians[..., 2] * cosine + radians[..., 3] * sine
    height = radians[..., 2] * sine + radians[..., 3] * cosine
    return torch.cat((radians[..., :2], width[..., None], height[..., None]), -1)


def cxcywh_to_xyxy(boxes):
    center, half = boxes[..., :2], boxes[..., 2:] * 0.5
    return torch.cat((center - half, center + half), -1)


def aligned_hbox_iou(boxes1, boxes2, eps=1e-7):
    first, second = cxcywh_to_xyxy(boxes1), cxcywh_to_xyxy(boxes2)
    lt = torch.maximum(first[..., :2], second[..., :2])
    rb = torch.minimum(first[..., 2:], second[..., 2:])
    intersection = (rb - lt).clamp_min(0).prod(-1)
    area1 = (first[..., 2:] - first[..., :2]).clamp_min(0).prod(-1)
    area2 = (second[..., 2:] - second[..., :2]).clamp_min(0).prod(-1)
    return intersection / (area1 + area2 - intersection).clamp_min(eps)


def pairwise_hbox_giou(boxes1, boxes2, eps=1e-7):
    first, second = cxcywh_to_xyxy(boxes1), cxcywh_to_xyxy(boxes2)
    lt = torch.maximum(first[:, None, :2], second[None, :, :2])
    rb = torch.minimum(first[:, None, 2:], second[None, :, 2:])
    intersection = (rb - lt).clamp_min(0).prod(-1)
    area1 = (first[:, 2:] - first[:, :2]).clamp_min(0).prod(-1)[:, None]
    area2 = (second[:, 2:] - second[:, :2]).clamp_min(0).prod(-1)[None]
    union = (area1 + area2 - intersection).clamp_min(eps)
    iou = intersection / union
    outer_lt = torch.minimum(first[:, None, :2], second[None, :, :2])
    outer_rb = torch.maximum(first[:, None, 2:], second[None, :, 2:])
    outer = (outer_rb - outer_lt).clamp_min(0).prod(-1).clamp_min(eps)
    return iou - (outer - union) / outer


def _xy_wh_r_to_gaussian(boxes):
    xy = boxes[..., :2]
    wh = boxes[..., 2:4].clamp_min(1e-7)
    angle = boxes[..., 4]
    cosine, sine = angle.cos(), angle.sin()
    rotation = torch.stack((cosine, -sine, sine, cosine), dim=-1)
    rotation = rotation.reshape(boxes.shape[:-1] + (2, 2))
    variance = torch.diag_embed((wh * 0.5).square())
    sigma = rotation @ variance @ rotation.transpose(-1, -2)
    return xy, sigma


def pairwise_kld_cost(pred, target, tau=1.0, eps=1e-7):
    """O2 GDCost KLD with log1p postprocessing, pairwise N x M."""
    p_xy, p_sigma = _xy_wh_r_to_gaussian(normalized_rbox_to_radians(pred))
    t_xy, t_sigma = _xy_wh_r_to_gaussian(normalized_rbox_to_radians(target))
    p_inv = torch.linalg.inv(p_sigma.clamp_min(-1e30) + torch.eye(2, device=pred.device) * eps)
    delta = (p_xy[:, None] - t_xy[None, :])[..., None]
    xy_distance = 0.5 * (
        delta.transpose(-1, -2) @ p_inv[:, None] @ delta
    ).squeeze(-1).squeeze(-1)
    trace = 0.5 * torch.einsum('nij,mji->nm', p_inv, t_sigma)
    log_det = 0.5 * (
        torch.logdet(p_sigma).clamp_min(math.log(eps))[:, None]
        - torch.logdet(t_sigma).clamp_min(math.log(eps))[None, :]
    )
    distance = (xy_distance + trace + log_det - 1.0).clamp_min(0)
    return torch.log1p(distance) / max(float(tau), eps)


def aligned_kld_loss(pred, target, tau=1.0, eps=1e-7):
    matrix = pairwise_kld_cost(pred, target, tau=tau, eps=eps)
    return matrix.diagonal()


def pairwise_chamfer_cost(pred, target):
    pred_corners = rbox_to_corners(normalized_rbox_to_radians(pred))
    target_corners = rbox_to_corners(normalized_rbox_to_radians(target))
    distances = torch.linalg.vector_norm(
        pred_corners[:, None, :, None, :] - target_corners[None, :, None, :, :],
        dim=-1,
    )
    pred_to_target = distances.min(dim=-1).values.mean(dim=-1)
    target_to_pred = distances.min(dim=-2).values.mean(dim=-1)
    return pred_to_target + target_to_pred
