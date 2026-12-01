"""Multi-object table mosaic, non-overlapping dish copy-paste, and real-world capture degradation with bbox invariant checks."""
from __future__ import annotations

import collections
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

DEFAULT_SIZE = 640
MIN_BOX_PX = 12.0
MIN_VISIBILITY = 0.25


@dataclass
class Sample:
    image: Image.Image
    boxes_xywh: np.ndarray    # (M, 4) float64
    category_ids: np.ndarray  # (M,) int64


def _xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    if len(boxes) == 0:
        return np.zeros((0, 4), dtype=np.float64)
    out = np.empty_like(boxes, dtype=np.float64)
    out[:, 0] = boxes[:, 0]
    out[:, 1] = boxes[:, 1]
    out[:, 2] = boxes[:, 0] + boxes[:, 2]
    out[:, 3] = boxes[:, 1] + boxes[:, 3]
    return out


def _iou_one_to_many(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    if len(others) == 0:
        return np.zeros((0,), dtype=np.float64)
    x1 = np.maximum(box[0], others[:, 0])
    y1 = np.maximum(box[1], others[:, 1])
    x2 = np.minimum(box[2], others[:, 2])
    y2 = np.minimum(box[3], others[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    a0 = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
    ao = np.maximum(0.0, others[:, 2] - others[:, 0]) * np.maximum(0.0, others[:, 3] - others[:, 1])
    union = a0 + ao - inter
    return np.where(union > 0.0, inter / np.where(union > 0.0, union, 1.0), 0.0)


def _clip_and_filter(
    boxes_xyxy: np.ndarray,
    orig_areas: np.ndarray,
    cat_ids: np.ndarray,
    width: int,
    height: int,
    *,
    min_box_px: float = MIN_BOX_PX,
    min_visibility: float = MIN_VISIBILITY,
) -> tuple[np.ndarray, np.ndarray]:
    if len(boxes_xyxy) == 0:
        return np.zeros((0, 4), dtype=np.float64), np.zeros((0,), dtype=np.int64)
    b = boxes_xyxy.astype(np.float64).copy()
    b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0.0, float(width))
    b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0.0, float(height))
    w = b[:, 2] - b[:, 0]
    h = b[:, 3] - b[:, 1]
    area = w * h
    vis = np.where(orig_areas > 0.0, area / np.maximum(orig_areas, 1e-9), 0.0)
    keep = (w >= min_box_px) & (h >= min_box_px) & (vis >= min_visibility)
    if not keep.any():
        return np.zeros((0, 4), dtype=np.float64), np.zeros((0,), dtype=np.int64)
    return np.stack([b[keep, 0], b[keep, 1], w[keep], h[keep]], axis=1), cat_ids[keep].astype(np.int64)


def compose_table_mosaic(samples: list[Sample], rng: np.random.Generator, *, out_size: int = DEFAULT_SIZE) -> tuple[Sample, dict]:
    """Compose 2 or 4 samples into a jittered 1x2, 2x1, or 2x2 table mosaic."""
    if len(samples) < 2:
        raise ValueError("compose_table_mosaic requires at least 2 samples")
    canvas = Image.new("RGB", (out_size, out_size), (242, 240, 236))
    all_xyxy, all_areas, all_cats = [], [], []

    if len(samples) >= 4:
        layout = "2x2"
        cx = int(round(rng.uniform(0.40, 0.60) * out_size))
        cy = int(round(rng.uniform(0.40, 0.60) * out_size))
        rects = [(0, 0, cx, cy), (cx, 0, out_size - cx, cy), (0, cy, cx, out_size - cy), (cx, cy, out_size - cx, out_size - cy)]
        chosen = samples[:4]
    else:
        if rng.random() < 0.5:
            layout = "1x2"
            cx = int(round(rng.uniform(0.40, 0.60) * out_size))
            rects = [(0, 0, cx, out_size), (cx, 0, out_size - cx, out_size)]
        else:
            layout = "2x1"
            cy = int(round(rng.uniform(0.40, 0.60) * out_size))
            rects = [(0, 0, out_size, cy), (0, cy, out_size, out_size - cy)]
        chosen = samples[:2]

    for smp, (rx, ry, rw, rh) in zip(chosen, rects):
        sw, sh = smp.image.size
        sc = min(rw / max(sw, 1), rh / max(sh, 1))
        nw, nh = max(1, int(round(sw * sc))), max(1, int(round(sh * sc)))
        resized = smp.image.resize((nw, nh), Image.BILINEAR)
        bg = tuple(int(v) for v in np.asarray(resized, dtype=np.uint8).mean(axis=(0, 1)).round())
        tile = Image.new("RGB", (rw, rh), bg)
        ox, oy = (rw - nw) // 2, (rh - nh) // 2
        tile.paste(resized, (ox, oy))
        canvas.paste(tile, (rx, ry))

        xyxy = _xywh_to_xyxy(smp.boxes_xywh)
        if len(xyxy):
            xyxy[:, [0, 2]] = xyxy[:, [0, 2]] * (nw / sw) + ox + rx
            xyxy[:, [1, 3]] = xyxy[:, [1, 3]] * (nh / sh) + oy + ry
            areas = np.maximum(0.0, xyxy[:, 2] - xyxy[:, 0]) * np.maximum(0.0, xyxy[:, 3] - xyxy[:, 1])
            all_xyxy.append(xyxy)
            all_areas.append(areas)
            all_cats.append(smp.category_ids.copy())

    if all_xyxy:
        boxes, cats = _clip_and_filter(
            np.concatenate(all_xyxy, axis=0),
            np.concatenate(all_areas, axis=0),
            np.concatenate(all_cats, axis=0),
            out_size,
            out_size,
        )
    else:
        boxes, cats = np.zeros((0, 4), dtype=np.float64), np.zeros((0,), dtype=np.int64)
    return Sample(image=canvas, boxes_xywh=boxes, category_ids=cats), {"op": "table_mosaic", "layout": layout, "boxes_out": len(cats)}


def _elliptical_feather(w: int, h: int) -> np.ndarray:
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt(((xx - (w - 1) / 2.0) / max(w / 2.0, 1.0)) ** 2 + ((yy - (h - 1) / 2.0) / max(h / 2.0, 1.0)) ** 2)
    return np.clip((1.05 - dist) / 0.22, 0.0, 1.0).astype(np.float32)


def compose_copy_paste(
    host: Sample,
    donors: list[Sample],
    rng: np.random.Generator,
    *,
    max_pastes: int = 2,
    max_paste_iou: float = 0.05,
) -> tuple[Sample, dict]:
    """Crop GT objects from donor samples and blend into non-overlapping regions of host."""
    wh, hh = host.image.size
    canvas = np.asarray(host.image.convert("RGB"), dtype=np.float32).copy()
    cur_xyxy = _xywh_to_xyxy(host.boxes_xywh)
    cur_cats = host.category_ids.copy()
    pasted = 0

    for donor in donors[:max_pastes]:
        if len(donor.boxes_xywh) == 0:
            continue
        di = int(rng.integers(0, len(donor.boxes_xywh)))
        dx, dy, dw, dh = donor.boxes_xywh[di]
        d_cat = int(donor.category_ids[di])
        dw_img, dh_img = donor.image.size
        x0, y0 = max(0, int(math.floor(dx))), max(0, int(math.floor(dy)))
        x1, y1 = min(dw_img, int(math.ceil(dx + dw))), min(dh_img, int(math.ceil(dy + dh)))
        if (x1 - x0) < MIN_BOX_PX or (y1 - y0) < MIN_BOX_PX:
            continue
        crop = donor.image.crop((x0, y0, x1, y1))
        cw, ch = crop.size
        target_side = rng.uniform(0.30, 0.50) * min(wh, hh)
        sc = target_side / max(cw, ch, 1)
        pw, ph = max(int(round(cw * sc)), int(MIN_BOX_PX)), max(int(round(ch * sc)), int(MIN_BOX_PX))
        if pw >= wh - 4 or ph >= hh - 4:
            continue

        for _ in range(24):
            px = int(rng.integers(0, max(1, wh - pw)))
            py = int(rng.integers(0, max(1, hh - ph)))
            cand = np.array([float(px), float(py), float(px + pw), float(py + ph)], dtype=np.float64)
            if len(cur_xyxy) == 0 or float(_iou_one_to_many(cand, cur_xyxy).max()) <= max_paste_iou:
                patch = np.asarray(crop.resize((pw, ph), Image.BILINEAR), dtype=np.float32)
                alpha = _elliptical_feather(pw, ph)[:, :, None]
                canvas[py:py + ph, px:px + pw] = patch * alpha + canvas[py:py + ph, px:px + pw] * (1.0 - alpha)
                cur_xyxy = np.vstack([cur_xyxy, cand[None, :]]) if len(cur_xyxy) else cand[None, :]
                cur_cats = np.concatenate([cur_cats, np.array([d_cat], dtype=np.int64)])
                pasted += 1
                break

    out_xywh = np.stack(
        [cur_xyxy[:, 0], cur_xyxy[:, 1], cur_xyxy[:, 2] - cur_xyxy[:, 0], cur_xyxy[:, 3] - cur_xyxy[:, 1]], axis=1
    ) if len(cur_xyxy) else np.zeros((0, 4), dtype=np.float64)
    return Sample(image=Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8)), boxes_xywh=out_xywh, category_ids=cur_cats), {
        "op": "copy_paste",
        "pasted": pasted,
        "boxes_out": len(cur_cats),
    }


def apply_capture_degradation(sample: Sample, rng: np.random.Generator) -> tuple[Sample, list[str]]:
    """Deterministic simulation of restaurant/mobile capture conditions (color temp, gamma, shadow, noise, JPEG)."""
    arr = np.asarray(sample.image.convert("RGB"), dtype=np.float32)
    applied: list[str] = []

    if rng.random() < 0.70:
        warm = float(rng.uniform(-0.12, 0.16))
        gains = np.array([1.0 + warm, 1.0 + 0.2 * warm, 1.0 - warm], dtype=np.float32)
        gains /= float(gains.mean())
        arr = arr * gains[None, None, :]
        applied.append("color_temp")

    if rng.random() < 0.65:
        gamma = float(rng.uniform(0.80, 1.30))
        scale = float(rng.uniform(0.85, 1.15))
        arr = np.power(np.clip(arr / 255.0, 0.0, 1.0), gamma) * (255.0 * scale)
        applied.append("exposure")

    if rng.random() < 0.45:
        h, w, _ = arr.shape
        yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        theta = float(rng.uniform(0.0, 2.0 * math.pi))
        grad = (xx - 0.5) * math.cos(theta) + (yy - 0.5) * math.sin(theta)
        mask = np.clip(1.0 - float(rng.uniform(0.15, 0.35)) * np.clip(grad + 0.3, 0.0, 1.0), 0.60, 1.0)
        arr = arr * mask[:, :, None]
        applied.append("shadow")

    if rng.random() < 0.45:
        sigma = float(rng.uniform(2.0, 8.0))
        arr = arr + rng.normal(0.0, sigma, size=arr.shape).astype(np.float32)
        applied.append("noise")

    img = Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8), mode="RGB")
    if rng.random() < 0.55:
        q = int(rng.integers(50, 86))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
        img.load()
        applied.append(f"jpeg_q{q}")

    return Sample(image=img, boxes_xywh=sample.boxes_xywh.copy(), category_ids=sample.category_ids.copy()), applied


def verify_bbox_invariants(sample: Sample) -> None:
    w, h = sample.image.size
    if len(sample.boxes_xywh) == 0 or len(sample.boxes_xywh) != len(sample.category_ids):
        raise ValueError("empty or mismatched boxes")
    b = sample.boxes_xywh
    if not np.isfinite(b).all():
        raise ValueError("non-finite coordinates")
    if (b[:, 0] < -1e-6).any() or (b[:, 1] < -1e-6).any():
        raise ValueError("negative box origin")
    if (b[:, 2] <= 0.0).any() or (b[:, 3] <= 0.0).any():
        raise ValueError("non-positive box dimensions")
    if ((b[:, 0] + b[:, 2]) > w + 1e-4).any() or ((b[:, 1] + b[:, 3]) > h + 1e-4).any():
        raise ValueError("box exceeds image bounds")


def run_augment_coco(coco_path: Path, img_dir: Path, out_dir: Path, *, count: int = 8, seed: int = 42) -> dict:
    data = json.loads(coco_path.read_text(encoding="utf-8"))
    ann_by_img: dict[str, list[dict]] = collections.defaultdict(list)
    for ann in data["annotations"]:
        ann_by_img[str(ann["image_id"])].append(ann)

    samples: list[Sample] = []
    for im in data["images"]:
        anns = ann_by_img.get(str(im["id"]), [])
        if not anns:
            continue
        with Image.open(img_dir / im["file_name"]) as handle:
            rgb = handle.convert("RGB")
            rgb.load()
        samples.append(Sample(
            image=rgb,
            boxes_xywh=np.array([[float(v) for v in a["bbox"]] for a in anns], dtype=np.float64),
            category_ids=np.array([int(a["category_id"]) for a in anns], dtype=np.int64),
        ))
    if len(samples) < 2:
        raise ValueError("need at least 2 annotated images")

    out_dir.mkdir(parents=True, exist_ok=True)
    img_out = out_dir / "images"
    img_out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    out_images, out_anns = [], []
    op_counts: collections.Counter[str] = collections.Counter()
    ann_id = 1
    before_avg = float(np.mean([len(s.boxes_xywh) for s in samples]))

    for i in range(count):
        if rng.random() < 0.55:
            k = 4 if (len(samples) >= 4 and rng.random() < 0.6) else 2
            idxs = rng.choice(len(samples), size=k, replace=False).tolist()
            smp, meta = compose_table_mosaic([samples[j] for j in idxs], rng)
        else:
            idxs = rng.choice(len(samples), size=min(3, len(samples)), replace=False).tolist()
            smp, meta = compose_copy_paste(samples[idxs[0]], [samples[j] for j in idxs[1:]], rng)
        smp, _ = apply_capture_degradation(smp, rng)
        verify_bbox_invariants(smp)
        op_counts[meta["op"]] += 1
        fname = f"aug_{i:04d}.jpg"
        smp.image.save(img_out / fname, format="JPEG", quality=92)
        w, h = smp.image.size
        img_id = 1000 + i
        out_images.append({"id": img_id, "file_name": fname, "width": w, "height": h})
        for box, cid in zip(smp.boxes_xywh, smp.category_ids):
            x, y, bw, bh = [round(float(v), 2) for v in box]
            out_anns.append({"id": ann_id, "image_id": img_id, "category_id": int(cid), "bbox": [x, y, bw, bh], "area": round(bw * bh, 2), "iscrowd": 0})
            ann_id += 1

    (out_dir / "instances_aug.json").write_text(
        json.dumps({"images": out_images, "annotations": out_anns, "categories": data["categories"]}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    after_avg = len(out_anns) / max(len(out_images), 1)
    summary = {
        "schema": "vision-det-augment-v1",
        "seed": seed,
        "output_images": len(out_images),
        "output_annotations": len(out_anns),
        "avg_boxes_before": round(before_avg, 2),
        "avg_boxes_after": round(after_avg, 2),
        "op_counts": dict(op_counts),
        "invariants_passed": True,
    }
    (out_dir / "aug_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary
