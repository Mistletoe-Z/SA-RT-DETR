#!/usr/bin/env python3
# -*- coding:utf-8 -*-
# ============================================================
# RT-DETR 推理脚本 —— 输出 YOLO 格式预测 TXT
# 与 generate_txt.py 输出格式完全一致：
#   每行: class_id cx cy w h score
#   坐标归一化到 [0, 1]
# ============================================================
# 用法:
#   python tools/rtdetr_predict.py \
#       -c configs/deploy/xml_saiti.yml \
#       -r weights/XML_saiti.pth \
#       --expert l \
#       --im-dir /path/to/bin_1_2_3/val/images \
#       --out-dir ./predictions/txt \
#       --device cuda:0
# ============================================================

import argparse
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from tqdm import tqdm

from src.core import YAMLConfig


# ============================================================


ROUTES = ('x', 'l', 'm')


def load_model(config_path, checkpoint_path, expert, device='cuda:0'):
    """加载 RT-DETR 模型"""
    cfg = YAMLConfig(config_path, resume=checkpoint_path)

    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    if 'ema' in checkpoint:
        state = checkpoint['ema']['module']
    else:
        state = checkpoint['model']

    cfg.model.load_state_dict(state, strict=True)
    cfg.model.fixed_expert = expert
    cfg.model.fixed_route_id = ROUTES.index(expert)
    model = cfg.model.deploy().to(device)
    postprocessor = cfg.postprocessor.deploy().to(device)
    model.eval()
    postprocessor.eval()
    return model, postprocessor


def predict_single_image(model, postprocessor, image, device, infer_size=640):
    """单图推理，返回归一化 cxcywh + scores。"""
    w, h = image.size
    orig_size = torch.tensor([[w, h]]).to(device)

    transforms = T.Compose([
        T.Resize((infer_size, infer_size)),
        T.ToTensor(),
    ])
    im_data = transforms(image)[None].to(device)

    with torch.no_grad():
        output = model(im_data)
        labels, boxes, scores = postprocessor(output, orig_size)

    # postprocessor.deploy() 返回像素坐标 xyxy；转换为归一化 cxcywh。
    boxes = boxes[0].cpu()
    labels = labels[0].cpu()
    scores = scores[0].cpu()
    boxes[:, 0::2].clamp_(0, w)
    boxes[:, 1::2].clamp_(0, h)
    scale = torch.tensor([w, h, w, h], dtype=boxes.dtype)
    boxes = boxes / scale
    x1, y1, x2, y2 = boxes.unbind(-1)
    boxes = torch.stack(((x1 + x2) / 2, (y1 + y2) / 2,
                         x2 - x1, y2 - y1), dim=-1)
    return labels, boxes, scores


def main():
    parser = argparse.ArgumentParser("RT-DETR 推理输出 TXT (YOLO 归一化格式)")

    parser.add_argument('-c', '--config', type=str, required=True,
                        help='模型配置文件路径')
    parser.add_argument('-r', '--resume', type=str, required=True,
                        help='模型权重文件路径 (.pth)')
    parser.add_argument('-d', '--device', type=str, default='cuda:0',
                        help='运行设备 (cuda:0 / cpu)')
    parser.add_argument('--expert', choices=ROUTES, required=True,
                        help='强制使用 X/L/M 专家；部署不调用 router')

    parser.add_argument('--im-dir', type=str, required=True,
                        help='待推理图片文件夹')
    parser.add_argument('--out-dir', type=str, required=True,
                        help='预测 TXT 保存文件夹')

    parser.add_argument('--infer-size', type=int, default=640,
                        help='推理图片尺寸')
    parser.add_argument('--conf', type=float, default=0.01,
                        help='底层过滤置信度 (建议极低，评估时再调阈值)')
    parser.add_argument('--num-classes', type=int, default=25,
                        help='期望模型类别数；赛题25类默认值为25')

    args = parser.parse_args()

    # 确保输出目录存在
    os.makedirs(args.out_dir, exist_ok=True)

    # 加载模型
    device = args.device if torch.cuda.is_available() else 'cpu'
    print(f"[INFO] Using device: {device}")
    model, postprocessor = load_model(
        args.config, args.resume, args.expert, device)
    print(f"[INFO] Model loaded from: {args.resume}")

    # 验证集按 bin1/bin2/bin3 分目录；递归扫描并保留相对路径。
    extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
    img_paths = []
    for root, _, files in os.walk(args.im_dir, followlinks=True):
        for name in files:
            if os.path.splitext(name)[1].lower() in extensions:
                img_paths.append(os.path.join(root, name))
    img_paths.sort()

    print(f"[INFO] Found {len(img_paths)} images in {args.im_dir}")

    total_time = 0
    total_dets = 0

    # ================= 核心推理循环 =================
    for img_path in tqdm(img_paths, desc="Inference Progress"):
        rel_name = os.path.splitext(os.path.relpath(img_path, args.im_dir))[0] + ".txt"
        txt_save_path = os.path.join(args.out_dir, rel_name)
        os.makedirs(os.path.dirname(txt_save_path), exist_ok=True)

        # 读取图片
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"[WARN] Cannot read image: {img_path}, error: {e}")
            continue

        img_w, img_h = image.size

        # 推理
        t0 = time.time()
        labels, boxes, scores = predict_single_image(
            model, postprocessor, image, device, args.infer_size)
        total_time += time.time() - t0

        # 写入 TXT
        with open(txt_save_path, 'w') as f:
            for i in range(len(labels)):
                score = float(scores[i])
                if score < args.conf:
                    continue

                class_id = int(labels[i])
                if not 0 <= class_id < args.num_classes:
                    raise ValueError(
                        f"Model produced class_id={class_id}, expected "
                        f"[0, {args.num_classes - 1}]. Check --config and "
                        "--num-classes."
                    )
                cx, cy, bw, bh = boxes[i].tolist()

                # 防越界
                cx = max(0.0, min(1.0, cx))
                cy = max(0.0, min(1.0, cy))
                bw = max(0.0, min(1.0, bw))
                bh = max(0.0, min(1.0, bh))

                line = f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} {score:.6f}\n"
                f.write(line)
                total_dets += 1

    print(f"\n[INFO] All predictions saved to: {args.out_dir}")
    print(f"[INFO] Total images: {len(img_paths)}")
    print(f"[INFO] Total detections (conf>={args.conf}): {total_dets}")
    avg_time = total_time / len(img_paths) if img_paths else 0.0
    print(f"[INFO] Total time: {total_time:.2f}s | Avg: {avg_time:.3f}s/img")


if __name__ == "__main__":
    main()
