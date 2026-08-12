#!/usr/bin/env python3
# RT-DETR 31-class eval (equiv to eval_3v2.py)
# Usage:
#   python tools/rtdetr_eval_31.py --pred-dir ./predictions/txt --confs 0.3 0.5 --save report.txt

import os, sys, glob, argparse, json


# ==================== 1. Core metrics ====================

def yolo_to_xyxy(cx, cy, w, h):
    return [cx - w/2.0, cy - h/2.0, cx + w/2.0, cy + h/2.0]



def obb_to_xyxy(points):
    """Convert YOLO-OBB 8 normalized corner points -> xyxy bounding box."""
    xs = [points[i] for i in range(0, 8, 2)]
    ys = [points[i] for i in range(1, 8, 2)]
    return [min(xs), min(ys), max(xs), max(ys)]
def calculate_iou(box1, box2):
    xi1 = max(box1[0], box2[0])
    yi1 = max(box1[1], box2[1])
    xi2 = min(box1[2], box2[2])
    yi2 = min(box1[3], box2[3])
    iw = max(0.0, xi2 - xi1)
    ih = max(0.0, yi2 - yi1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    a1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    a2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    return inter / (a1 + a2 - inter)


def read_boxes_from_txt(txt_path, is_pred=False):
    boxes = []
    if not os.path.exists(txt_path):
        return boxes
    with open(txt_path, "r") as f:
        for line in f.readlines():
            data = line.strip().split()
            if len(data) == 0:
                continue
            cls = int(data[0])
            if is_pred:
                cx, cy, w, h = map(float, data[1:5])
                bbox = yolo_to_xyxy(cx, cy, w, h)
                box_info = {"class_id": cls, "bbox": bbox, "matched": False}
                if len(data) >= 6:
                    box_info["score"] = float(data[5])
                else:
                    raise ValueError(f"Prediction file {txt_path} missing score column!")
            else:
                # GT: may be OBB (9 cols) or standard (5 cols)
                if len(data) == 9:
                    points = list(map(float, data[1:9]))
                    bbox = obb_to_xyxy(points)
                elif len(data) == 5:
                    cx, cy, w, h = map(float, data[1:5])
                    bbox = yolo_to_xyxy(cx, cy, w, h)
                else:
                    raise ValueError(f"GT file {txt_path}: unsupported {len(data)} columns")
                box_info = {"class_id": cls, "bbox": bbox, "matched": False}
            boxes.append(box_info)
    return boxes


def load_coco_data(gt_json, pred_dir):
    """Load normalized GT boxes directly from a COCO annotation JSON."""
    with open(gt_json, "r", encoding="utf-8") as f:
        coco = json.load(f)
    anns_by_image = {}
    for ann in coco.get("annotations", []):
        if ann.get("iscrowd", 0):
            continue
        anns_by_image.setdefault(ann["image_id"], []).append(ann)

    all_data = []
    for image in coco.get("images", []):
        file_name = image["file_name"]
        width, height = float(image["width"]), float(image["height"])
        gts = []
        for ann in anns_by_image.get(image["id"], []):
            x, y, w, h = map(float, ann["bbox"][:4])
            gts.append({
                "class_id": int(ann["category_id"]),
                "bbox": yolo_to_xyxy(
                    (x + w / 2.0) / width, (y + h / 2.0) / height,
                    w / width, h / height,
                ),
                "matched": False,
            })
        relative_pred = os.path.splitext(file_name)[0] + ".txt"
        pred_path = os.path.join(pred_dir, relative_pred)
        if not os.path.exists(pred_path):
            pred_path = os.path.join(pred_dir, os.path.basename(relative_pred))
        all_data.append({
            "name": file_name,
            "gts": gts,
            "preds": read_boxes_from_txt(pred_path, is_pred=True),
        })
    return all_data


def get_macro_category(class_id):
    if 0 <= class_id <= 14:
        return "plane"
    elif 15 <= class_id <= 24:
        return "ship"
    elif 25 <= class_id <= 30:
        return "vehicle"
    return "unknown"


def evaluate_image(gt_boxes, pred_boxes):
    stats = {
        "global": {"tp": 0, "fp": 0, "fn": 0},
        "ship": {"tp": 0, "fp": 0, "fn": 0},
        "plane": {"tp": 0, "fp": 0, "fn": 0},
        "vehicle": {"tp": 0, "fp": 0, "fn": 0},
    }
    for i in range(31):
        stats[f"sub_{i}"] = {"tp": 0, "fp": 0, "fn": 0}

    pred_boxes.sort(key=lambda x: x["score"], reverse=True)

    for pred in pred_boxes:
        macro_pred = get_macro_category(pred["class_id"])
        best_iou, best_gt_idx = 0.0, -1
        iou_threshold = 0.35 if 25 <= pred["class_id"] <= 30 else 0.50

        for idx, gt in enumerate(gt_boxes):
            if pred["class_id"] != gt["class_id"] or gt["matched"]:
                continue
            iou = calculate_iou(pred["bbox"], gt["bbox"])
            if iou > best_iou:
                best_iou, best_gt_idx = iou, idx

        if best_iou >= iou_threshold:
            stats["global"]["tp"] += 1
            stats[macro_pred]["tp"] += 1
            stats[f"sub_{pred['class_id']}"]["tp"] += 1
            gt_boxes[best_gt_idx]["matched"] = True
        else:
            stats["global"]["fp"] += 1
            stats[macro_pred]["fp"] += 1
            stats[f"sub_{pred['class_id']}"]["fp"] += 1

    for gt in gt_boxes:
        if not gt["matched"]:
            macro_gt = get_macro_category(gt["class_id"])
            stats["global"]["fn"] += 1
            stats[macro_gt]["fn"] += 1
            stats[f"sub_{gt['class_id']}"]["fn"] += 1

    return stats


# ==================== 2. Class names ====================

CLASS_NAMES = {
    0: "A16_FA-18", 1: "A14_KC-135", 2: "A2_C-130", 3: "A13_F-15",
    4: "A1_SU-35", 5: "A17_TU-95", 6: "A5_F-16", 7: "A19_SU-34",
    8: "A3_C-17", 9: "A9_P-3C", 10: "A20_SU-24", 11: "A8_B-52",
    12: "A10_B-1B", 13: "A12_TU-22", 14: "A7_E-3",
    15: "Aircraft carrier", 16: "Cargo", 17: "Destroyer",
    18: "Fishing Vessel", 19: "Frigate", 20: "Landing",
    21: "Motorboat", 22: "Sailboat", 23: "Submarine", 24: "Yacht",
    25: "CV", 26: "LMV", 27: "SMV", 28: "AFV", 29: "MCV", 30: "FSC",
}


# ==================== 3. Tee output ====================

class Tee:
    def __init__(self, filepath):
        self.file = open(filepath, "w", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, data):
        self.stdout.write(data)
        self.file.write(data)

    def flush(self):
        self.stdout.flush()
        self.file.flush()

    def close(self):
        self.file.close()


# ==================== 4. Main ====================

def main():
    parser = argparse.ArgumentParser("RT-DETR 31-class eval")
    parser.add_argument("--gt-dir", type=str,
                        default="/mnt/disk2/tzb/data/all/labels/val")
    parser.add_argument("--gt-json", type=str, default=None,
                        help="COCO instances JSON; when set, --gt-dir is ignored")
    parser.add_argument("--pred-dir", type=str, required=True)
    parser.add_argument("--confs", nargs="+", type=float, default=[0.5])
    parser.add_argument("--save", type=str, default=None,
                        help="Save report to file")
    args = parser.parse_args()

    tee = None
    if args.save:
        tee = Tee(args.save)
        sys.stdout = tee

    gt_files = [] if args.gt_json else glob.glob(os.path.join(args.gt_dir, "*.txt"))
    if not args.gt_json and not gt_files:
        print(f"[ERROR] No GT files found in {args.gt_dir}")
        if tee:
            sys.stdout = tee.stdout
            tee.close()
        return

    print("Loading data...")
    if args.gt_json and not os.path.exists(args.gt_json):
        print(f"[ERROR] COCO GT JSON not found: {args.gt_json}")
        return
    all_data = (load_coco_data(args.gt_json, args.pred_dir)
                if args.gt_json else [])
    for gt_path in ([] if args.gt_json else gt_files):
        fname = os.path.basename(gt_path)
        pred_path = os.path.join(args.pred_dir, fname)
        all_data.append({
            "name": fname,
            "gts": read_boxes_from_txt(gt_path, is_pred=False),
            "preds": read_boxes_from_txt(pred_path, is_pred=True),
        })
    print(f"Loaded {len(all_data)} images.\n")

    for conf in sorted(args.confs, reverse=True):
        total_stats = {
            "global": {"tp": 0, "fp": 0, "fn": 0},
            "ship": {"tp": 0, "fp": 0, "fn": 0},
            "plane": {"tp": 0, "fp": 0, "fn": 0},
            "vehicle": {"tp": 0, "fp": 0, "fn": 0},
        }
        for i in range(31):
            total_stats[f"sub_{i}"] = {"tp": 0, "fp": 0, "fn": 0}

        for data in all_data:
            gt_boxes = [{"class_id": b["class_id"], "bbox": b["bbox"], "matched": False}
                        for b in data["gts"]]
            pred_boxes = [p for p in data["preds"] if p["score"] >= conf]

            if len(pred_boxes) == 0:
                for gt in gt_boxes:
                    macro_gt = get_macro_category(gt["class_id"])
                    total_stats["global"]["fn"] += 1
                    total_stats[macro_gt]["fn"] += 1
                    total_stats[f"sub_{gt['class_id']}"]["fn"] += 1
                continue

            img_stats = evaluate_image(gt_boxes, pred_boxes)
            for k in total_stats:
                total_stats[k]["tp"] += img_stats[k]["tp"]
                total_stats[k]["fp"] += img_stats[k]["fp"]
                total_stats[k]["fn"] += img_stats[k]["fn"]

        sub_metrics = []
        for i in range(31):
            tp = total_stats[f"sub_{i}"]["tp"]
            fp = total_stats[f"sub_{i}"]["fp"]
            fn = total_stats[f"sub_{i}"]["fn"]
            r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f = fp / (fp + tp) if (fp + tp) > 0 else 0.0
            sub_metrics.append({"id": i, "tp": tp, "fp": fp, "fn": fn, "r": r, "f": f})

        global_macro_r = sum(m["r"] for m in sub_metrics) / 31.0
        global_macro_f = sum(m["f"] for m in sub_metrics) / 31.0
        plane_macro_r = sum(m["r"] for m in sub_metrics[0:15]) / 15.0
        plane_macro_f = sum(m["f"] for m in sub_metrics[0:15]) / 15.0
        ship_macro_r = sum(m["r"] for m in sub_metrics[15:25]) / 10.0
        ship_macro_f = sum(m["f"] for m in sub_metrics[15:25]) / 10.0
        vehicle_macro_r = sum(m["r"] for m in sub_metrics[25:31]) / 6.0
        vehicle_macro_f = sum(m["f"] for m in sub_metrics[25:31]) / 6.0

        sep = "=" * 75
        dash = "-" * 75

        print(f"\n\n{sep}")
        print(f"  Evaluation Report [Conf >= {conf}]")
        print(f"{sep}")

        print(f"[ Module 1: Micro-Average (official rigid metrics) ]")
        print(f"{dash}")
        print(f"{'Category':<14} | {'Recall':<15} | {'FDR':<15} | {'Details (TP / FP / FN)'}")
        print(f"{dash}")

        for key, name in [("global", "  Global(micro)"), ("ship", "  Ship(micro)"),
                          ("plane", "  Plane(micro)"), ("vehicle", "  Vehicle(micro)")]:
            tp, fp, fn = total_stats[key]["tp"], total_stats[key]["fp"], total_stats[key]["fn"]
            r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f = fp / (fp + tp) if (fp + tp) > 0 else 0.0
            tag = ""
            if key == "global":
                tag = f"  [Recall:{'OK' if r>=0.85 else 'NG'} FDR:{'OK' if f<=0.20 else 'NG'}]"
            print(f"{name:<13} | {r*100:>6.2f}%         | {f*100:>6.2f}%         | TP:{tp:<5} FP:{fp:<5} FN:{fn:<5}{tag}")
        print(f"{sep}\n")

        print(f"{sep}")
        print(f"[ Module 2: Macro-Average & Per-Class Details ]")
        print(f"{dash}")
        print(f"{'Category':<14} | {'Recall':<15} | {'FDR':<15} | {'Num Classes'}")
        print(f"{dash}")
        print(f"{'  Global(macro)':<13} | {global_macro_r*100:>6.2f}%         | {global_macro_f*100:>6.2f}%         | 31")
        print(f"{'  Ship(macro)':<13} | {ship_macro_r*100:>6.2f}%         | {ship_macro_f*100:>6.2f}%         | 10")
        print(f"{'  Plane(macro)':<13} | {plane_macro_r*100:>6.2f}%         | {plane_macro_f*100:>6.2f}%         | 15")
        print(f"{'  Vehicle(macro)':<13} | {vehicle_macro_r*100:>6.2f}%         | {vehicle_macro_f*100:>6.2f}%         | 6")
        print(f"{dash}")

        def print_row(m):
            name = CLASS_NAMES[m["id"]]
            print(f"[{m['id']:02d}] {name:<14} | {m['r']*100:>6.2f}%         | {m['f']*100:>6.2f}%         | TP:{m['tp']:<4} FP:{m['fp']:<4} FN:{m['fn']:<4}")

        print("  [Plane]")
        for m in sub_metrics[0:15]:
            print_row(m)
        print(f"{dash}")
        print("  [Ship]")
        for m in sub_metrics[15:25]:
            print_row(m)
        print(f"{dash}")
        print("  [Vehicle]")
        for m in sub_metrics[25:31]:
            print_row(m)
        print(f"{sep}")

    if tee:
        sys.stdout = tee.stdout
        tee.close()
        print(f"[INFO] Report saved to: {args.save}")


if __name__ == "__main__":
    main()