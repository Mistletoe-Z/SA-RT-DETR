# XML_saiti 最终部署工程

本工程使用一个共享 PResNet-50 backbone 和 X/L/M 三个专家。部署时由调用方明确指定专家，不调用 router。

## 文件

- 配置：`configs/deploy/xml_saiti.yml`
- 权重：`weights/XML_saiti.pth`
- 推理：`tools/rtdetr_predict.py`
- 完整验证：`tools/validate_deployment.py`
- 验证报告：`validation/bin123_full_forward.json`

权重是仅保留最终 EMA 状态的推理 checkpoint：

- 大小：403,694,996 bytes
- SHA256：`67c489690a4bb86f4989100d6613bb75517c0bad450302f08c2282fd2a7f71c5`
- 状态键：1711

## 推理

在 `rtdetrv2_pytorch` 目录执行：

```bash
python tools/rtdetr_predict.py \
  -c configs/deploy/xml_saiti.yml \
  -r weights/XML_saiti.pth \
  --expert l \
  --im-dir /path/to/images \
  --out-dir /path/to/predictions \
  --device cuda:0 \
  --conf 0.60
```

`--expert` 必须是 `x`、`l` 或 `m`。输出为归一化 YOLO HBB：

```text
class_id cx cy width height score
```

输出坐标会裁剪到原图范围。

## bin123 完整验证

```bash
export SA_COMPETITION_DATA_ROOT=/mnt/disk/tzb/data/数据集_8_2_recovered_3_sep_aug_v1
python tools/validate_deployment.py \
  --config configs/deploy/xml_saiti.yml \
  --checkpoint weights/XML_saiti.pth \
  --output validation/bin123_full_forward.json \
  --device cuda:0 \
  --score 0.60 \
  --iou 0.50
```

899 张验证图的完整 `image → backbone → 指定专家 → postprocessor → 原图坐标` 结果：

| 专家 | Precision | Recall | FDR | F1 |
|---|---:|---:|---:|---:|
| X | 0.929563 | 0.900497 | 0.070437 | 0.913152 |
| L | 0.930287 | 0.917180 | 0.069713 | 0.922437 |
| M | 0.909918 | 0.894805 | 0.090082 | 0.901295 |

坐标审计覆盖 135 张非方形图：

- top-k 类别不一致：0
- top-k 分数最大误差：0
- 原图坐标映射最大误差：0 像素
- NaN/Inf：0
- 倒置框：0
- 边界裁剪前后 Precision、Recall、FDR、F1 差值：全部为 0

X、L、M decoder 均使用第 5 层输出。
