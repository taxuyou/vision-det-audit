from __future__ import annotations

import numpy as np

from vision_det_audit.error_analysis import ClassCatalog, ImageGT, QueryPred, analyze_errors, match_image


def test_multibox_nms_greedy_matching_and_extra_fp():
    gt = ImageGT(
        image_id="img1",
        file_name="a.png",
        source="src_a",
        width=640,
        height=640,
        boxes_xywh=np.array([[10.0, 10.0, 100.0, 100.0], [300.0, 300.0, 120.0, 120.0]]),
        class_ids=np.array([0, 1], dtype=np.int64),
    )
    pred = QueryPred(
        boxes_xyxy=np.array([
            [12.0, 12.0, 108.0, 108.0],
            [13.0, 13.0, 109.0, 109.0],  # duplicate suppressed by NMS 0.7
            [304.0, 304.0, 416.0, 416.0],
            [490.0, 20.0, 600.0, 120.0],  # extra FP >= 0.30
        ]),
        top_labels=np.array([
            [0, 1, 2, 3, 4],
            [2, 0, 1, 3, 4],
            [1, 0, 2, 3, 4],
            [3, 0, 1, 2, 4],
        ], dtype=np.int64),
        top_scores=np.array([
            [0.92, 0.04, 0.02, 0.01, 0.005],
            [0.85, 0.05, 0.02, 0.01, 0.005],
            [0.88, 0.05, 0.02, 0.01, 0.005],
            [0.51, 0.05, 0.02, 0.01, 0.005],
        ]),
        orig_size=np.array([640, 640], dtype=np.int64),
    )
    recs, fps = match_image(pred, gt)
    assert len(recs) == 2
    assert all(r["matched"] for r in recs)
    assert [int(r["top_ids"][0]) for r in recs] == [0, 1]
    assert len(fps) == 1
    assert fps[0]["pred1_id"] == 3


def test_mutual_confusion_merge_simulation_and_label_suspect():
    catalog = ClassCatalog(
        vocab=["C0", "C1", "C2", "C3", "C4", "C5"],
        names={"C0": "stew", "C1": "soup", "C2": "rice", "C3": "egg", "C4": "fish", "C5": "coffee"},
    )
    box_wh = np.array([[100.0, 100.0, 200.0, 200.0]])
    box_xy = np.array([[100.0, 100.0, 300.0, 300.0]])
    gt = {}
    preds = {}

    def add(i: str, cid: int, top_l: list[int], top_s: list[float]):
        gt[i] = ImageGT(i, f"{i}.png", "src_a", 640, 640, box_wh, np.array([cid], dtype=np.int64))
        preds[i] = QueryPred(box_xy, np.array([top_l], dtype=np.int64), np.array([top_s]), np.array([640, 640]))

    # 2 stew -> soup, 2 soup -> stew, 1 stew correct, 1 soup correct
    add("i1", 0, [1, 0, 2, 3, 4], [0.75, 0.65, 0.03, 0.02, 0.01])
    add("i2", 0, [1, 0, 2, 3, 4], [0.76, 0.64, 0.03, 0.02, 0.01])
    add("i3", 0, [0, 1, 2, 3, 4], [0.85, 0.10, 0.03, 0.01, 0.005])
    add("i4", 1, [0, 1, 2, 3, 4], [0.78, 0.66, 0.03, 0.02, 0.01])
    add("i5", 1, [0, 1, 2, 3, 4], [0.77, 0.62, 0.03, 0.02, 0.01])
    add("i6", 1, [1, 0, 2, 3, 4], [0.84, 0.11, 0.03, 0.01, 0.005])
    # Label suspect: GT is 5 (coffee), pred1 is 0 (score 0.95 >= stew mean 0.85), GT outside top5 [0..4]
    add("i7", 5, [0, 1, 2, 3, 4], [0.95, 0.02, 0.01, 0.005, 0.002])

    base = analyze_errors(gt, preds, catalog, min_pair_count=2)
    assert len(base["mutual_clusters"]) == 1
    assert base["mutual_clusters_total_gain_pp"] > 50.0
    assert len(base["label_suspects"]) == 1
    assert base["label_suspects"][0]["image_id"] == "i7"

    merged = analyze_errors(gt, preds, catalog, min_pair_count=2, merge_aliases=base["draft_merge_aliases"])
    assert merged["overall_pct"]["top1"] > base["overall_pct"]["top1"]
