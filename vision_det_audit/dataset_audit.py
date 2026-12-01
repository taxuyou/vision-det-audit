"""Multi-source detection manifest auditor: hash dedupe, cross-class high-IoU conflict quarantine, and water-filling sampler."""
from __future__ import annotations

import collections
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class ManifestRow:
    row_id: str
    source: str
    image_sha256: str
    width: int
    height: int
    boxes_xywh: list[list[float]]
    labels: list[str]
    file_name: str = ""


def box_iou_xywh(a: list[float], b: list[float]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    if aw <= 0.0 or ah <= 0.0 or bw <= 0.0 or bh <= 0.0:
        return 0.0
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return 0.0 if union <= 0.0 else inter / union


def max_cross_row_iou(row_a: ManifestRow, row_b: ManifestRow) -> float:
    best = 0.0
    for ba in row_a.boxes_xywh:
        for bb in row_b.boxes_xywh:
            v = box_iou_xywh(ba, bb)
            if v > best:
                best = v
    return best


def validate_row_boxes(row: ManifestRow) -> list[str]:
    issues: list[str] = []
    if row.width <= 0 or row.height <= 0:
        issues.append("invalid_image_dimensions")
    if len(row.boxes_xywh) != len(row.labels):
        issues.append("boxes_labels_length_mismatch")
    if not row.boxes_xywh:
        issues.append("empty_annotations")
    for idx, box in enumerate(row.boxes_xywh):
        if len(box) != 4:
            issues.append(f"box[{idx}]_not_xywh")
            continue
        x, y, w, h = box
        if w <= 0.0 or h <= 0.0:
            issues.append(f"box[{idx}]_non_positive_size")
        if x < -1e-3 or y < -1e-3 or (x + w) > row.width + 1e-3 or (y + h) > row.height + 1e-3:
            issues.append(f"box[{idx}]_out_of_bounds")
    return issues


def load_manifest_jsonl(path: Path) -> list[ManifestRow]:
    rows: list[ManifestRow] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        obj = json.loads(line)
        rows.append(
            ManifestRow(
                row_id=str(obj.get("row_id", f"row-{line_no}")),
                source=str(obj["source"]),
                image_sha256=str(obj["image_sha256"]),
                width=int(obj["width"]),
                height=int(obj["height"]),
                boxes_xywh=[[float(v) for v in b] for b in obj["boxes_xywh"]],
                labels=[str(c) for c in obj["labels"]],
                file_name=str(obj.get("file_name", "")),
            )
        )
    return rows


def water_filling_allocate(available_by_source: dict[str, int], cap: int) -> dict[str, int]:
    """Allocate up to `cap` items across sources as evenly as possible (deterministic water-filling)."""
    if cap <= 0 or not available_by_source:
        return {k: 0 for k in available_by_source}
    total_avail = sum(max(0, v) for v in available_by_source.values())
    if total_avail <= cap:
        return {k: max(0, v) for k, v in available_by_source.items()}

    alloc = {k: 0 for k in available_by_source}
    rem = cap
    active = sorted(k for k, v in available_by_source.items() if v > 0)
    while rem > 0 and active:
        share = max(1, rem // len(active))
        next_active: list[str] = []
        for src in active:
            room = available_by_source[src] - alloc[src]
            take = min(room, share, rem)
            alloc[src] += take
            rem -= take
            if available_by_source[src] - alloc[src] > 0:
                next_active.append(src)
            if rem == 0:
                break
        active = next_active
    return alloc


def audit_manifest(
    rows: Iterable[ManifestRow],
    *,
    conflict_iou: float = 0.10,
    cap_per_class: int | None = None,
) -> dict:
    """Audit multi-source manifest rows for geometry errors, duplicates, and cross-class conflicts."""
    row_list = list(rows)
    invalid_rows: list[dict] = []
    valid_rows: list[ManifestRow] = []

    for r in row_list:
        issues = validate_row_boxes(r)
        if issues:
            invalid_rows.append({"row_id": r.row_id, "source": r.source, "issues": issues})
        else:
            valid_rows.append(r)

    by_hash: dict[str, list[ManifestRow]] = collections.defaultdict(list)
    for r in valid_rows:
        by_hash[r.image_sha256].append(r)

    kept_rows: list[ManifestRow] = []
    same_class_deduped = 0
    cross_class_conflicts: list[dict] = []
    disjoint_multi_label_groups: list[dict] = []

    for img_hash in sorted(by_hash.keys()):
        group = by_hash[img_hash]
        if len(group) == 1:
            kept_rows.append(group[0])
            continue

        distinct_label_sets = {tuple(sorted(set(r.labels))) for r in group}
        if len(distinct_label_sets) == 1:
            # Exact same hash and same class label set -> keep deterministic first, dedupe the rest
            chosen = sorted(group, key=lambda r: (r.source, r.row_id))[0]
            kept_rows.append(chosen)
            same_class_deduped += len(group) - 1
            continue

        # Cross-class duplicate hash: inspect pairwise IoU between rows with different label sets
        max_iou = 0.0
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                if set(group[i].labels) != set(group[j].labels):
                    max_iou = max(max_iou, max_cross_row_iou(group[i], group[j]))

        labels_involved = sorted({lbl for r in group for lbl in r.labels})
        sources_involved = sorted({r.source for r in group})
        if max_iou >= conflict_iou:
            cross_class_conflicts.append({
                "image_sha256": img_hash,
                "row_ids": [r.row_id for r in group],
                "sources": sources_involved,
                "labels": labels_involved,
                "max_iou": round(max_iou, 4),
                "action": "quarantined",
            })
        else:
            disjoint_multi_label_groups.append({
                "image_sha256": img_hash,
                "row_ids": [r.row_id for r in group],
                "sources": sources_involved,
                "labels": labels_involved,
                "max_iou": round(max_iou, 4),
                "action": "review_mergeable_disjoint",
            })

    # Per-class counts before & after sampling cap
    cls_source_counts: dict[str, dict[str, int]] = collections.defaultdict(lambda: collections.defaultdict(int))
    for r in kept_rows:
        for lbl in set(r.labels):
            cls_source_counts[lbl][r.source] += 1

    sampling_summary = None
    if cap_per_class is not None:
        before_total = 0
        after_total = 0
        per_class_alloc: dict[str, dict] = {}
        for lbl in sorted(cls_source_counts.keys()):
            avail = dict(cls_source_counts[lbl])
            alloc = water_filling_allocate(avail, cap_per_class)
            b_sum = sum(avail.values())
            a_sum = sum(alloc.values())
            before_total += b_sum
            after_total += a_sum
            per_class_alloc[lbl] = {
                "before": b_sum,
                "after": a_sum,
                "by_source": alloc,
            }
        sampling_summary = {
            "cap_per_class": cap_per_class,
            "class_assignments_before": before_total,
            "class_assignments_after": after_total,
            "per_class": per_class_alloc,
        }

    pair_counter: collections.Counter[tuple[str, str]] = collections.Counter()
    for c in cross_class_conflicts:
        labs = c["labels"]
        for i in range(len(labs)):
            for j in range(i + 1, len(labs)):
                pair_counter[(labs[i], labs[j])] += 1

    top_conflict_pairs = [
        {"label_a": a, "label_b": b, "count": cnt}
        for (a, b), cnt in pair_counter.most_common(20)
    ]

    return {
        "schema": "vision-det-dataset-audit-v1",
        "conflict_iou_threshold": conflict_iou,
        "rows_total": len(row_list),
        "rows_invalid": len(invalid_rows),
        "unique_hashes_valid": len(by_hash),
        "rows_kept": len(kept_rows),
        "same_class_deduped_rows": same_class_deduped,
        "cross_class_conflict_groups": len(cross_class_conflicts),
        "cross_class_conflict_rows": sum(len(c["row_ids"]) for c in cross_class_conflicts),
        "disjoint_multi_label_groups": len(disjoint_multi_label_groups),
        "active_classes": len(cls_source_counts),
        "sources": sorted({r.source for r in valid_rows}),
        "invalid_rows": invalid_rows,
        "top_conflict_pairs": top_conflict_pairs,
        "cross_class_conflicts": cross_class_conflicts,
        "disjoint_groups": disjoint_multi_label_groups,
        "sampling": sampling_summary,
    }
