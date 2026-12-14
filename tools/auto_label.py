#!/usr/bin/env python3
"""
auto_label.py — automatic annotation of satellite images, no human in the loop (standalone, runs on a laptop GPU/CPU).

  image / TIF (any size)  ->  640 x 640 tiles  ->  3 teachers x {640, 960 px} x {original, flip} = 12 views per tile
  ->  Weighted Boxes Fusion (score = agreement of the views)  ->  PSO-tuned weights and head/tail thresholds
  ->  annotations for the whole image

Needs the package made on the pod by make_label_package.py:
  auto_label_pkg/weights/{B1_copy_paste,B1_rfs,B1_labeled_only}.pt, auto_label_pkg/package_info.json
Python packages: ultralytics, ensemble-boxes, opencv-python, numpy

Usage
  python auto_label.py --input my_image.tif                      # one image (jpg / png / tif)
  python auto_label.py --input folder_with_images/               # every image in a folder
  python auto_label.py --input samples/images --gt samples/labels # also compare with manual labels (demo)
  python auto_label.py --input my_image.tif --fast               # 3 views instead of 12 (faster, slightly fewer objects)
Outputs (in --out, default auto_label_output/):
  <name>_labels.txt       YOLO format for the whole image: class x_center y_center width height (normalised)
  <name>_boxes.csv        class_id, class_name, score, x1, y1, x2, y2 in pixels
  <name>_annotated.jpg    the image with the boxes drawn (with --gt: blue = matches manual, red = extra, yellow dashed = missed)
"""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

T = 640
IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def parse_args():
    p = argparse.ArgumentParser(description="Automatic annotation of satellite images")
    p.add_argument("--input", required=True, help="an image file or a folder of images")
    p.add_argument("--pkg", default=str(Path(__file__).resolve().parent), help="folder with weights/ and package_info.json")
    p.add_argument("--out", default="auto_label_output")
    p.add_argument("--gt", default="", help="folder with manual YOLO labels (same file names) for a comparison picture")
    p.add_argument("--fast", action="store_true", help="3 views (teachers at 640 px only) instead of 12")
    p.add_argument("--device", default="", help="'0' for the first GPU, 'cpu'; default: GPU if available")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--no_draw", action="store_true")
    return p.parse_args()


def load_pkg(pkg):
    info = json.loads((Path(pkg) / "package_info.json").read_text())
    from ultralytics import YOLO
    models = [YOLO(str(Path(pkg) / "weights" / f"{t}.pt")) for t in info["teachers"]]
    return info, models


def tiles_of(img):
    h, w = img.shape[:2]
    for y in range(0, h, T):
        for x in range(0, w, T):
            t = np.zeros((T, T, 3), np.uint8); part = img[y:y + T, x:x + T]
            t[:part.shape[0], :part.shape[1]] = part
            yield x, y, t


def predict_views(models, tiles, scales, flips, device, half):
    """per tile: dict (teacher, scale, flip) -> (boxes px, scores, classes)"""
    out = [dict() for _ in tiles]
    for ti, m in enumerate(models):
        for s in scales:
            for f in flips:
                ims = [np.ascontiguousarray(t[:, ::-1]) for t in tiles] if f else tiles
                res = m.predict(ims, imgsz=s, conf=0.01, iou=0.6, max_det=1051, device=device, half=half, verbose=False)
                for k, r in enumerate(res):
                    b = r.boxes.xyxy.cpu().numpy().astype(np.float32)
                    if f and len(b):
                        b = np.stack([T - b[:, 2], b[:, 1], T - b[:, 0], b[:, 3]], 1)
                    out[k][(ti, s, f)] = (b, r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int))
    return out


def fuse(views, th, tail):
    from ensemble_boxes import weighted_boxes_fusion
    bl, sl, cl, wl = [], [], [], []
    for (ti, s, f), (b, sc, c) in views.items():
        w = th[ti] * (1.0 if s == 640 else th[3])
        if w < 0.05:
            continue
        bl.append(np.clip(b / T, 0, 1).tolist()); sl.append(sc.tolist()); cl.append(c.tolist()); wl.append(w)
    if not wl or sum(len(x) for x in bl) == 0:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)
    b, s, c = weighted_boxes_fusion(bl, sl, cl, weights=wl, iou_thr=float(th[4]), skip_box_thr=0.0, conf_type="avg")
    b, s, c = np.asarray(b) * T, np.asarray(s), np.asarray(c).astype(int)
    keep = s >= np.where(tail[c], th[6], th[5])
    return b[keep], s[keep], c[keep]


def read_gt(p, w, h):
    b, c = [], []
    if p and Path(p).exists():
        for l in Path(p).read_text().splitlines():
            t = l.split()
            if len(t) == 5:
                k = int(float(t[0])); x, y, bw, bh = map(float, t[1:])
                c.append(k); b.append([(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h])
    return np.array(b, float).reshape(-1, 4), np.array(c, int)


def match(pb, pc, gb, gc):
    tp = np.zeros(len(pb), bool); hit = np.zeros(len(gb), bool)
    if len(pb) and len(gb):
        ix1 = np.maximum(pb[:, None, 0], gb[None, :, 0]); iy1 = np.maximum(pb[:, None, 1], gb[None, :, 1])
        ix2 = np.minimum(pb[:, None, 2], gb[None, :, 2]); iy2 = np.minimum(pb[:, None, 3], gb[None, :, 3])
        inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
        ar = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
        iou = inter / (ar(pb)[:, None] + ar(gb)[None, :] - inter + 1e-9); iou[pc[:, None] != gc[None, :]] = 0
        for i in np.argsort(-iou.max(1)):
            j = np.where(~hit & (iou[i] >= 0.5))[0]
            if len(j):
                j = j[np.argmax(iou[i, j])]; hit[j] = True; tp[i] = True
    return tp, hit


def dashed_rect(img, p1, p2, color, th=1, dash=6):
    (x1, y1), (x2, y2) = p1, p2
    for a, b in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
        n = max(1, int(np.hypot(b[0] - a[0], b[1] - a[1]) // dash))
        for i in range(0, n, 2):
            s = (int(a[0] + (b[0] - a[0]) * i / n), int(a[1] + (b[1] - a[1]) * i / n))
            e = (int(a[0] + (b[0] - a[0]) * min(i + 1, n) / n), int(a[1] + (b[1] - a[1]) * min(i + 1, n) / n))
            cv2.line(img, s, e, color, th)


def draw(img, b, s, c, names, gt=None):
    out = img.copy(); lw = max(1, round(max(img.shape[:2]) / 1500))
    BLUE, RED, YEL, WHITE = (214, 120, 42), (72, 73, 227), (0, 161, 237), (255, 255, 255)   # BGR of #2a78d6 #e34948 #eda100
    tp = None
    if gt is not None:
        tp, hit = match(b, c, *gt)
        for bb, h in zip(gt[0], hit):
            if not h:
                dashed_rect(out, tuple(map(int, bb[:2])), tuple(map(int, bb[2:])), YEL, lw)
    for i, (bb, sc, cc) in enumerate(zip(b, s, c)):
        col = WHITE if tp is None else (BLUE if tp[i] else RED)
        x1, y1, x2, y2 = map(int, bb)
        cv2.rectangle(out, (x1, y1), (x2, y2), col, lw)
        if (x2 - x1) * (y2 - y1) >= 400:   # name only on boxes big enough to carry it
            cv2.putText(out, f"{names[cc]} {sc:.2f}", (x1, max(10, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1, cv2.LINE_AA)
    return out


def main():
    a = parse_args()
    import torch
    device = a.device or ("0" if torch.cuda.is_available() else "cpu"); half = device != "cpu"
    info, models = load_pkg(a.pkg)
    th = np.array(info["theta"], float); tail = np.array(info["tail"], bool); names = info["names"]
    scales, flips = ([640], [0]) if a.fast else ([640, 960], [0, 1])
    src = Path(a.input)
    files = [src] if src.is_file() else sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXT)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    print(f"[auto_label] {len(files)} image(s), device {device}, {len(models) * len(scales) * len(flips)} views per tile, "
          f"theta {np.round(th, 3).tolist()}", flush=True)
    tot = {"boxes": 0, "tp": 0, "gt": 0}; t_all = time.time()
    for fp in files:
        t0 = time.time()
        img = cv2.imread(str(fp), cv2.IMREAD_COLOR)
        if img is None:
            print(f"[skip] cannot read {fp}"); continue
        h, w = img.shape[:2]; tl = list(tiles_of(img)); B, S, Cc = [], [], []
        for i in range(0, len(tl), a.batch):
            part = tl[i:i + a.batch]
            for (x, y, _), v in zip(part, predict_views(models, [t for _, _, t in part], scales, flips, device, half)):
                b, s, c = fuse(v, th, tail)
                if len(b):
                    b = b + np.array([x, y, x, y]); b[:, [0, 2]] = b[:, [0, 2]].clip(0, w); b[:, [1, 3]] = b[:, [1, 3]].clip(0, h)
                    B.append(b); S.append(s); Cc.append(c)
        b = np.concatenate(B) if B else np.zeros((0, 4)); s = np.concatenate(S) if S else np.zeros(0)
        c = np.concatenate(Cc) if Cc else np.zeros(0, int)
        stem = fp.stem
        with open(out / f"{stem}_labels.txt", "w") as f:
            for bb, cc in zip(b, c):
                f.write(f"{cc} {(bb[0] + bb[2]) / 2 / w:.6f} {(bb[1] + bb[3]) / 2 / h:.6f} {(bb[2] - bb[0]) / w:.6f} {(bb[3] - bb[1]) / h:.6f}\n")
        with open(out / f"{stem}_boxes.csv", "w", newline="") as f:
            wr = csv.writer(f); wr.writerow(["class_id", "class_name", "score", "x1", "y1", "x2", "y2"])
            for bb, sc, cc in zip(b, s, c):
                wr.writerow([cc, names[cc], f"{sc:.3f}", *[f"{v:.1f}" for v in bb]])
        gt = None; msg = ""
        if a.gt:
            gt = read_gt(Path(a.gt) / f"{stem}.txt", w, h)
            tp, hit = match(b, c, *gt); tot["tp"] += int(tp.sum()); tot["gt"] += len(gt[1])
            P = tp.sum() / max(1, len(b)); R = hit.sum() / max(1, len(gt[1]))
            msg = f"  vs manual: {len(gt[1])} manual, P {P:.2f} R {R:.2f}"
        if not a.no_draw:
            cv2.imwrite(str(out / f"{stem}_annotated.jpg"), draw(img, b, s, c, names, gt), [cv2.IMWRITE_JPEG_QUALITY, 92])
        tot["boxes"] += len(b)
        counts = np.bincount(c, minlength=len(names)); top = np.argsort(-counts)[:5]
        print(f"[{fp.name}] {w}x{h}, {len(tl)} tiles, {len(b)} objects ({', '.join(f'{names[k]} {counts[k]}' for k in top if counts[k])})"
              f"{msg}  {time.time() - t0:.1f}s", flush=True)
    if a.gt and tot["gt"]:
        P = tot["tp"] / max(1, tot["boxes"]); R = tot["tp"] / tot["gt"]
        print(f"[all] automatic vs manual: P {P:.3f} R {R:.3f} F1 {2 * P * R / max(1e-9, P + R):.3f}")
    print(f"[done] {out.resolve()}  ({time.time() - t_all:.1f}s)")


if __name__ == "__main__":
    main()
