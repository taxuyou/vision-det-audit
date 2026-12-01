from __future__ import annotations

from vision_det_audit.dataset_audit import ManifestRow, audit_manifest, water_filling_allocate


def test_audit_dedupes_same_class_and_quarantines_high_iou_conflicts():
    rows = [
        # Clean unique row
        ManifestRow("r1", "src_a", "hash_clean", 640, 640, [[10, 10, 100, 100]], ["rice"]),
        # Same-class duplicate across sources -> deduped cleanly
        ManifestRow("r2", "src_a", "hash_same", 640, 640, [[20, 20, 120, 120]], ["soup"]),
        ManifestRow("r3", "src_b", "hash_same", 640, 640, [[22, 22, 118, 118]], ["soup"]),
        # Cross-class high-IoU conflict on same object -> quarantined
        ManifestRow("r4", "src_a", "hash_conf", 640, 640, [[100, 100, 200, 200]], ["cocoa"]),
        ManifestRow("r5", "src_b", "hash_conf", 640, 640, [[105, 105, 195, 195]], ["hot_chocolate"]),
        # Cross-class disjoint boxes (IoU == 0) -> flagged as disjoint review
        ManifestRow("r6", "src_a", "hash_disj", 640, 640, [[10, 10, 100, 100]], ["rice"]),
        ManifestRow("r7", "src_b", "hash_disj", 640, 640, [[400, 400, 100, 100]], ["egg_roll"]),
        # Invalid out-of-bounds box -> rejected before dedupe
        ManifestRow("r8", "src_b", "hash_bad", 640, 640, [[600, 600, 100, 100]], ["rice"]),
    ]
    res = audit_manifest(rows, conflict_iou=0.10, cap_per_class=2)
    assert res["rows_total"] == 8
    assert res["rows_invalid"] == 1
    assert res["rows_kept"] == 2
    assert res["same_class_deduped_rows"] == 1
    assert res["cross_class_conflict_groups"] == 1
    assert res["cross_class_conflict_rows"] == 2
    assert res["disjoint_multi_label_groups"] == 1
    assert res["top_conflict_pairs"][0]["label_a"] == "cocoa"
    assert res["top_conflict_pairs"][0]["label_b"] == "hot_chocolate"


def test_water_filling_balances_skewed_sources():
    alloc = water_filling_allocate({"src_a": 500, "src_b": 100, "src_c": 40}, cap=300)
    assert sum(alloc.values()) == 300
    assert alloc == {"src_a": 160, "src_b": 100, "src_c": 40}
