import torch

from src.zoo.rtdetr.matcher import HungarianMatcher
from src.zoo.rtdetr.rtdetrv2_criterion import RTDETRCriterionv2


def synthetic_case():
    probabilities = torch.full((1, 2, 25), 0.01)
    probabilities[0, 0, 2] = 0.60
    probabilities[0, 0, 3] = 0.59
    probabilities[0, 1, 2] = 0.55
    probabilities[0, 1, 3] = 0.01
    logits = torch.logit(probabilities).requires_grad_()
    boxes = torch.tensor([[[0.5, 0.5, 0.2, 0.2], [0.5, 0.5, 0.2, 0.2]]])
    targets = [{
        "labels": torch.tensor([2]),
        "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]]),
    }]
    return logits, boxes, targets


def matcher(weight=0.0):
    return HungarianMatcher(
        weight_dict={"cost_class": 1, "cost_bbox": 0, "cost_giou": 0},
        use_focal_loss=True,
        confusion_pairs=[[2, 3]],
        confusion_cost_weight=weight,
    )


def test_continuous_confusion_cost_changes_ambiguous_assignment():
    logits, boxes, targets = synthetic_case()
    outputs = {"pred_logits": logits, "pred_boxes": boxes}
    plain_query = matcher(0.0)(outputs, targets)["indices"][0][0]
    aware_query = matcher(0.5)(outputs, targets)["indices"][0][0]
    assert plain_query.tolist() == [0]
    assert aware_query.tolist() == [1]


def test_pairwise_loss_pushes_target_and_confuser_apart():
    logits, boxes, targets = synthetic_case()
    criterion = RTDETRCriterionv2(
        matcher(0.5),
        {"loss_pairwise_confusion": 1.0},
        ["pairwise_confusion"],
        num_classes=25,
        pairwise_confusion_pairs=[[2, 3]],
        pairwise_confusion_margin=1.0,
    )
    loss = criterion(
        {"pred_logits": logits, "pred_boxes": boxes}, targets
    )["loss_pairwise_confusion"]
    loss.backward()
    assert logits.grad[0, 1, 2] < 0
    assert logits.grad[0, 1, 3] > 0
