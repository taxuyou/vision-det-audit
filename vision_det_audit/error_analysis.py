"""Multi-box greedy top-K object detection error analyzer, mutual-confusion clusterer, and label-suspect finder."""
from __future__ import annotations

import collections
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TOP_K = 5
DEFAULT_MATCH_IOU = 0.50
DEFAULT_NMS_IOU = 0.70
DEFAULT_SCORE_MIN = 0.01
DEFAULT_DISPLAY_SCORE = 0.30
DEFAULT_MUTUAL_RATE_PCT = 10.0


@dataclass(frozen=True)
class ClassCatalog:
    vocab: list[str]
    names: dict[str, str]


@dataclass(frozen=True)
class ImageGT:
    image_id: str
    file_name: str
    source: str
    width: int
    height: int
    boxes_xywh: np.ndarray  # (M, 4)
    class_ids: np.ndarray   # (M,)


@dataclass(frozen=True)
class QueryPred:
    boxes_xyxy: np.ndarray  # (Q, 4)
    top_labels: np.ndarray  # (Q, K)
    top_scores: np.ndarray  # (Q, K)
    orig_size: np.ndarray   # (2,)


def load_classes(path: Path) -> ClassCatalog:
    data = json.loads(path.read_text(encoding="utf-8"))
    codes = data["codes"]
    names = data["names"]
    if sorted(int(v) for v in codes.values()) != list(range(len(codes))):
        raise ValueError("class ids must be contiguous 0..N-1")
    vocab = [""] * len(codes)
    for code, cid in codes.items():
        vocab[int(cid)] = str(code)
    return ClassCatalog(vocab=vocab, names={c: str(names[c]) for c in vocab})


def load_coco_gt(path: Path, vocab_size: int) -> dict[str, ImageGT]:
    data = json.loads(path.read_text(encoding="utf-8"))
    ann_by_img: dict[str, list[dict]] = collections.defaultdict(list)
    for ann in data["annotations"]:
        ann_by_img[str(ann["image_id"])].append(ann)

    out: dict[str, ImageGT] = {}
    for img in data["images"]:
        img_id = str(img["id"])
        anns = ann_by_img.get(img_id, [])
        if not anns:
            continue
        boxes = np.array([[float(v) for v in a["bbox"]] for a in anns], dtype=np.float64)
        cids = np.array([int(a["category_id"]) for a in anns], dtype=np.int64)
        if cids.min() < 0 or cids.max() >= vocab_size:
            raise ValueError(f"category_id out of range on image {img_id}")
        fname = str(img.get("file_name", ""))
        src = str(img.get("source") or (fname.split("/", 1)[0] if "/" in fname else "default"))
        out[img_id] = ImageGT(
            image_id=img_id,
            file_name=fname,
            source=src,
            width=int(img["width"]),
            height=int(img["height"]),
            boxes_xywh=boxes,
            class_ids=cids,
        )
    if not out:
        raise ValueError("COCO ground truth has no annotated images")
    return out


def load_predictions_npz(paths: list[Path], gt_by_img: dict[str, ImageGT], vocab_size: int) -> dict[str, QueryPred]:
    preds: dict[str, QueryPred] = {}
    for path in paths:
        with np.load(path, allow_pickle=False) as npz:
            image_ids = [str(x) for x in npz["image_ids"]]
            qboxes = npz["query_boxes"]
            tlabels = npz["top_labels"]
            tscores = npz["top_scores"]
            orig_sizes = npz["orig_sizes"]
        for i, img_id in enumerate(image_ids):
            if img_id not in gt_by_img:
                continue
            if img_id in preds:
                raise ValueError(f"duplicate prediction for image {img_id}")
            tl = tlabels[i, :, :TOP_K].astype(np.int64)
            ts = tscores[i, :, :TOP_K].astype(np.float64)
            if tl.min() < 0 or tl.max() >= vocab_size:
                raise ValueError(f"top_labels out of range on {img_id}")
            preds[img_id] = QueryPred(
                boxes_xyxy=qboxes[i].astype(np.float64),
                top_labels=tl,
                top_scores=ts,
                orig_size=orig_sizes[i].astype(np.int64),
            )
    if not preds:
        raise ValueError("no predictions overlapped with ground truth")
    return preds


def iou_matrix_xyxy(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    aa = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    ab = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = aa[:, None] + ab[None, :] - inter
    valid = union > 0.0
    return np.where(valid, inter / np.where(valid, union, 1.0), 0.0)


def xywh_to_xyxy(boxes_xywh: np.ndarray) -> np.ndarray:
    out = np.empty_like(boxes_xywh, dtype=np.float64)
    out[:, 0] = boxes_xywh[:, 0]
    out[:, 1] = boxes_xywh[:, 1]
    out[:, 2] = boxes_xywh[:, 0] + boxes_xywh[:, 2]
    out[:, 3] = boxes_xywh[:, 1] + boxes_xywh[:, 3]
    return out


def nms_queries(boxes_xyxy: np.ndarray, scores: np.ndarray, *, score_min: float, nms_iou: float) -> list[int]:
    cand = np.flatnonzero(scores >= score_min)
    if cand.size == 0:
        return []
    order = cand[np.argsort(-scores[cand], kind="mergesort")]
    kept: list[int] = []
    for idx in order.tolist():
        if not kept:
            kept.append(idx)
            continue
        ious = iou_matrix_xyxy(boxes_xyxy[idx:idx + 1], boxes_xyxy[kept])[0]
        if float(ious.max()) <= nms_iou:
            kept.append(idx)
    return kept


def match_image(
    pred: QueryPred,
    gt: ImageGT,
    *,
    match_iou: float = DEFAULT_MATCH_IOU,
    nms_iou: float = DEFAULT_NMS_IOU,
    score_min: float = DEFAULT_SCORE_MIN,
    display_score: float = DEFAULT_DISPLAY_SCORE,
) -> tuple[list[dict], list[dict]]:
    """Greedy 1-to-1 query-to-GT matching after class-agnostic query NMS.

    Returns (gt_records, unmatched_fp_queries).
    """
    q_scores = pred.top_scores[:, 0]
    kept = nms_queries(pred.boxes_xyxy, q_scores, score_min=score_min, nms_iou=nms_iou)
    gt_xyxy = xywh_to_xyxy(gt.boxes_xywh)
    n_gt = len(gt.class_ids)
    matched_q = [-1] * n_gt
    matched_iou = [0.0] * n_gt
    used_gt = [False] * n_gt
    extra_fps: list[dict] = []

    if kept:
        iou_mat = iou_matrix_xyxy(pred.boxes_xyxy[kept], gt_xyxy)
        for qi_pos, q_idx in enumerate(kept):
            best_g = -1
            best_val = match_iou
            for g in range(n_gt):
                if used_gt[g]:
                    continue
                val = float(iou_mat[qi_pos, g])
                if val >= best_val and (best_g == -1 or val > best_val):
                    best_val = val
                    best_g = g
            if best_g >= 0:
                used_gt[best_g] = True
                matched_q[best_g] = q_idx
                matched_iou[best_g] = best_val
            elif float(q_scores[q_idx]) >= display_score:
                extra_fps.append({
                    "query_index": int(q_idx),
                    "box_xyxy": [round(float(v), 2) for v in pred.boxes_xyxy[q_idx]],
                    "pred1_id": int(pred.top_labels[q_idx, 0]),
                    "score": float(q_scores[q_idx]),
                })

    fallback_q = int(np.argmax(q_scores))
    records: list[dict] = []
    for g in range(n_gt):
        q = matched_q[g]
        is_matched = q >= 0
        q_ref = q if is_matched else fallback_q
        records.append({
            "image_id": gt.image_id,
            "file_name": gt.file_name,
            "source": gt.source,
            "gt_index": g,
            "is_multibox": n_gt > 1,
            "gt_class_id": int(gt.class_ids[g]),
            "gt_bbox_xywh": [round(float(v), 2) for v in gt.boxes_xywh[g]],
            "pred_box_xyxy": [round(float(v), 2) for v in pred.boxes_xyxy[q_ref]] if is_matched else None,
            "matched": is_matched,
            "matched_iou": round(float(matched_iou[g]), 4),
            "query_score": float(q_scores[q_ref]),
            "top_ids": pred.top_labels[q_ref].copy(),
            "top_scores": pred.top_scores[q_ref].copy(),
        })
    return records, extra_fps


def mutual_confusion_clusters(
    conf: np.ndarray,
    n_class: np.ndarray,
    *,
    mutual_rate_pct: float = DEFAULT_MUTUAL_RATE_PCT,
    min_pair_count: int = 2,
) -> list[list[int]]:
    rate_ok = (100.0 * conf >= mutual_rate_pct * n_class[:, None]) & (n_class[:, None] > 0) & (conf >= min_pair_count)
    mutual = rate_ok & rate_ok.T
    np.fill_diagonal(mutual, False)
    seen = np.zeros(len(n_class), dtype=bool)
    comps: list[list[int]] = []
    for start in range(len(n_class)):
        if seen[start] or not mutual[start].any():
            continue
        seen[start] = True
        stack, members = [start], []
        while stack:
            node = stack.pop()
            members.append(node)
            for nb in np.flatnonzero(mutual[node]):
                if not seen[nb]:
                    seen[nb] = True
                    stack.append(int(nb))
        comps.append(sorted(members))
    return comps


def detect_label_suspects(
    pred1: np.ndarray,
    gt_ids: np.ndarray,
    matched: np.ndarray,
    query_scores: np.ndarray,
    top_ids: np.ndarray,
    vocab_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    correct = matched & (pred1 == gt_ids)
    cnt = np.bincount(pred1[correct], minlength=vocab_size)
    tot = np.bincount(pred1[correct], weights=query_scores[correct], minlength=vocab_size)
    ref = np.full(vocab_size, np.nan, dtype=np.float64)
    has_ref = cnt > 0
    ref[has_ref] = tot[has_ref] / cnt[has_ref]
    per_ref = ref[pred1]
    outside_top5 = ~np.any(top_ids == gt_ids[:, None], axis=1)
    suspect = outside_top5 & (~np.isnan(per_ref)) & (query_scores >= per_ref)
    return suspect, per_ref


def analyze_errors(
    gt_by_img: dict[str, ImageGT],
    preds: dict[str, QueryPred],
    catalog: ClassCatalog,
    *,
    match_iou: float = DEFAULT_MATCH_IOU,
    nms_iou: float = DEFAULT_NMS_IOU,
    score_min: float = DEFAULT_SCORE_MIN,
    display_score: float = DEFAULT_DISPLAY_SCORE,
    mutual_rate_pct: float = DEFAULT_MUTUAL_RATE_PCT,
    min_pair_count: int = 2,
    merge_aliases: dict[str, str] | None = None,
) -> dict:
    """Run full multi-box error analysis. Optional `merge_aliases` simulates class merges."""
    vocab = catalog.vocab
    names = catalog.names
    vocab_size = len(vocab)

    # Optional alias map (class_id -> canonical class_id) for merge simulation
    name_to_id = {names[c]: i for i, c in enumerate(vocab)}
    alias_id_map = np.arange(vocab_size, dtype=np.int64)
    if merge_aliases:
        for src_name, dst_name in merge_aliases.items():
            if src_name in name_to_id and dst_name in name_to_id:
                alias_id_map[name_to_id[src_name]] = name_to_id[dst_name]

    records: list[dict] = []
    extra_fps_by_img: dict[str, list[dict]] = {}
    multibox_images = 0

    for img_id in sorted(preds.keys()):
        gt = gt_by_img[img_id]
        recs, fps = match_image(
            preds[img_id],
            gt,
            match_iou=match_iou,
            nms_iou=nms_iou,
            score_min=score_min,
            display_score=display_score,
        )
        records.extend(recs)
        extra_fps_by_img[img_id] = fps
        if len(gt.class_ids) > 1:
            multibox_images += 1

    total = len(records)
    gt_ids = alias_id_map[np.array([r["gt_class_id"] for r in records], dtype=np.int64)]
    matched = np.array([r["matched"] for r in records], dtype=bool)
    q_scores = np.array([r["query_score"] for r in records], dtype=np.float64)
    top_ids = alias_id_map[np.stack([r["top_ids"] for r in records], axis=0)]
    pred1 = top_ids[:, 0]
    sources = np.array([r["source"] for r in records])
    is_mb = np.array([r["is_multibox"] for r in records], dtype=bool)

    k_max = top_ids.shape[1]
    hits = {k: matched & np.any(top_ids[:, :k] == gt_ids[:, None], axis=1) for k in range(1, k_max + 1)}
    n_cls = np.bincount(gt_ids, minlength=vocab_size)
    has = n_cls > 0
    cls_top1 = 100.0 * np.bincount(gt_ids[hits[1]], minlength=vocab_size) / np.maximum(n_cls, 1)

    wrong = matched & (pred1 != gt_ids)
    conf = np.bincount(gt_ids[wrong] * vocab_size + pred1[wrong], minlength=vocab_size * vocab_size).reshape(vocab_size, vocab_size)

    suspect_mask, ref_scores = detect_label_suspects(pred1, gt_ids, matched, q_scores, top_ids, vocab_size)
    comps = mutual_confusion_clusters(conf, n_cls, mutual_rate_pct=mutual_rate_pct, min_pair_count=min_pair_count)

    clusters: list[dict] = []
    gain_total = 0
    draft_aliases: dict[str, str] = {}
    for members in comps:
        mm = np.zeros(vocab_size, dtype=bool)
        mm[members] = True
        gt_in = mm[gt_ids]
        before = int(np.sum(hits[1] & gt_in))
        after = int(np.sum(matched & gt_in & mm[pred1]))
        items = int(np.sum(gt_in))
        gain_total += after - before
        canon = max(members, key=lambda c: (int(n_cls[c]), -members.index(c)))
        canon_name = names[vocab[canon]]
        for c in members:
            if c != canon and names[vocab[c]] != canon_name:
                draft_aliases[names[vocab[c]]] = canon_name
        clusters.append({
            "approved": False,
            "canonical_name": canon_name,
            "codes": [vocab[c] for c in members],
            "names": [names[vocab[c]] for c in members],
            "instances": items,
            "top1_before_pct": 100.0 * before / items if items else 0.0,
            "top1_after_pct": 100.0 * after / items if items else 0.0,
            "overall_gain_pp": 100.0 * (after - before) / total if total else 0.0,
        })
    clusters.sort(key=lambda r: (-r["overall_gain_pp"], r["canonical_name"]))

    def slice_stats(mask: np.ndarray) -> dict | None:
        cnt = int(mask.sum())
        if cnt == 0:
            return None
        return {
            "instances": cnt,
            "box_recall_pct": round(100.0 * float(matched[mask].mean()), 2),
            "top1_pct": round(100.0 * float(hits[1][mask].mean()), 2),
            "top3_pct": round(100.0 * float(hits[min(3, k_max)][mask].mean()), 2),
            "top5_pct": round(100.0 * float(hits[min(5, k_max)][mask].mean()), 2),
            "suspects": int(np.sum(suspect_mask & mask)),
        }

    by_source = {s: slice_stats(sources == s) for s in sorted(set(sources.tolist()))}
    by_cardinality = {
        "single_box": slice_stats(~is_mb),
        "multi_box": slice_stats(is_mb),
    }

    suspects = []
    for idx in np.flatnonzero(suspect_mask):
        r = records[int(idx)]
        g_code = vocab[int(gt_ids[idx])]
        p_code = vocab[int(pred1[idx])]
        suspects.append({
            "image_id": r["image_id"],
            "file_name": r["file_name"],
            "source": r["source"],
            "gt_name": names[g_code],
            "pred1_name": names[p_code],
            "query_score": round(float(q_scores[idx]), 4),
            "pred1_reference_mean": round(float(ref_scores[idx]), 4),
            "box_matched": bool(matched[idx]),
        })

    per_image_details: dict[str, dict] = {}
    for idx, r in enumerate(records):
        img_id = r["image_id"]
        if img_id not in per_image_details:
            per_image_details[img_id] = {
                "image_id": img_id,
                "file_name": r["file_name"],
                "source": r["source"],
                "instances": [],
                "extra_fps": [
                    {**fp, "pred1_name": names[vocab[fp["pred1_id"]]]}
                    for fp in extra_fps_by_img.get(img_id, [])
                ],
            }
        g_id = int(gt_ids[idx])
        p_id = int(pred1[idx])
        top3_list = [
            {"name": names[vocab[int(cid)]], "score": round(float(sc), 3)}
            for cid, sc in zip(top_ids[idx, :3], r["top_scores"][:3])
        ]
        per_image_details[img_id]["instances"].append({
            "gt_index": r["gt_index"],
            "gt_name": names[vocab[g_id]],
            "gt_bbox_xywh": r["gt_bbox_xywh"],
            "pred_box_xyxy": r["pred_box_xyxy"],
            "matched": bool(matched[idx]),
            "matched_iou": r["matched_iou"],
            "pred1_name": names[vocab[p_id]],
            "query_score": round(float(q_scores[idx]), 3),
            "hit_top1": bool(hits[1][idx]),
            "hit_top3": bool(hits[min(3, k_max)][idx]),
            "label_suspect": bool(suspect_mask[idx]),
            "top3": top3_list,
        })

    return {
        "schema": "vision-det-error-analysis-v1",
        "config": {
            "match_iou": match_iou,
            "nms_iou": nms_iou,
            "score_min": score_min,
            "display_score": display_score,
            "mutual_rate_pct": mutual_rate_pct,
            "min_pair_count": min_pair_count,
            "merge_aliases_applied": dict(merge_aliases or {}),
        },
        "images_evaluated": len(preds),
        "multibox_images": multibox_images,
        "gt_instances": total,
        "box_recall_pct": round(100.0 * float(matched.mean()), 2),
        "unmatched_gt": int(total - matched.sum()),
        "extra_fp_at_display": sum(len(v) for v in extra_fps_by_img.values()),
        "overall_pct": {
            "top1": round(100.0 * float(hits[1].mean()), 2),
            "top3": round(100.0 * float(hits[min(3, k_max)].mean()), 2),
            "top5": round(100.0 * float(hits[min(5, k_max)].mean()), 2),
            "class_mean_top1": round(float(cls_top1[has].mean()), 2) if has.any() else 0.0,
        },
        "by_source": by_source,
        "by_cardinality": by_cardinality,
        "mutual_clusters": clusters,
        "mutual_clusters_total_gain_pp": round(100.0 * gain_total / total, 2) if total else 0.0,
        "draft_merge_aliases": draft_aliases,
        "label_suspects": suspects,
        "per_image": per_image_details,
    }
