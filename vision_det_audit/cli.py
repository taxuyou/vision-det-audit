"""CLI entrypoint for vision-det-audit (`python -m vision_det_audit ...` or `vdet-audit ...`)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from vision_det_audit.augment import run_augment_coco
from vision_det_audit.dataset_audit import audit_manifest, load_manifest_jsonl
from vision_det_audit.error_analysis import (
    DEFAULT_DISPLAY_SCORE,
    DEFAULT_MATCH_IOU,
    DEFAULT_MUTUAL_RATE_PCT,
    DEFAULT_NMS_IOU,
    DEFAULT_SCORE_MIN,
    analyze_errors,
    load_classes,
    load_coco_gt,
    load_predictions_npz,
)
from vision_det_audit.report import render_audit_markdown, render_error_markdown


def cmd_audit(args: argparse.Namespace) -> int:
    rows = load_manifest_jsonl(args.manifest)
    res = audit_manifest(rows, conflict_iou=args.conflict_iou, cap_per_class=args.cap)
    md = render_audit_markdown(res)
    if args.out:
        args.out.write_text(md + "\n", encoding="utf-8")
    if args.json_out:
        args.json_out.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"Audited {res['rows_total']} rows ({res['unique_hashes_valid']} unique valid hashes)\n"
        f"  kept={res['rows_kept']}  same_class_deduped={res['same_class_deduped_rows']}  "
        f"conflicts_quarantined={res['cross_class_conflict_groups']}  "
        f"disjoint_review={res['disjoint_multi_label_groups']}  invalid={res['rows_invalid']}"
    )
    return 0


def cmd_errors(args: argparse.Namespace) -> int:
    catalog = load_classes(args.classes)
    gt = load_coco_gt(args.gt, len(catalog.vocab))
    preds = load_predictions_npz(args.preds, gt, len(catalog.vocab))
    merge_aliases = json.loads(args.merge_aliases.read_text(encoding="utf-8")) if args.merge_aliases else None
    res = analyze_errors(
        gt,
        preds,
        catalog,
        match_iou=args.match_iou,
        nms_iou=args.nms_iou,
        score_min=args.score_min,
        display_score=args.display_score,
        mutual_rate_pct=args.mutual_rate_pct,
        min_pair_count=args.min_pair_count,
        merge_aliases=merge_aliases,
    )
    md = render_error_markdown(res)
    if args.out:
        args.out.write_text(md + "\n", encoding="utf-8")
    if args.json_out:
        args.json_out.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    ov = res["overall_pct"]
    print(
        f"Evaluated {res['images_evaluated']} images ({res['gt_instances']} GT instances, {res['multibox_images']} multi-box)\n"
        f"  box_recall={res['box_recall_pct']:.2f}%  top1={ov['top1']:.2f}%  "
        f"top3={ov['top3']:.2f}%  top5={ov['top5']:.2f}%  extra_fp={res['extra_fp_at_display']}\n"
        f"  mutual_clusters={len(res['mutual_clusters'])} (+{res['mutual_clusters_total_gain_pp']:.2f}pp)  "
        f"label_suspects={len(res['label_suspects'])}"
    )
    return 0


def cmd_augment(args: argparse.Namespace) -> int:
    summary = run_augment_coco(args.coco, args.img_dir, args.out, count=args.count, seed=args.seed)
    print(
        f"Augmented {summary['output_images']} images ({summary['output_annotations']} boxes) "
        f"avg_boxes={summary['avg_boxes_before']:.2f}->{summary['avg_boxes_after']:.2f} "
        f"invariants_passed={summary['invariants_passed']}"
    )
    return 0


def cmd_web(args: argparse.Namespace) -> int:
    from vision_det_audit.web import serve

    serve(args.demo_dir, host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="vdet-audit", description="Multi-source COCO detection audit and error analysis")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_aud = sub.add_parser("audit", help="Audit multi-source manifest for conflicts, duplicates, and box bounds")
    p_aud.add_argument("--manifest", type=Path, required=True)
    p_aud.add_argument("--conflict-iou", type=float, default=0.10)
    p_aud.add_argument("--cap", type=int, default=None, help="Optional water-filling cap per class")
    p_aud.add_argument("--out", type=Path, default=None, help="Write Markdown report")
    p_aud.add_argument("--json-out", type=Path, default=None, help="Write JSON report")
    p_aud.set_defaults(func=cmd_audit)

    p_err = sub.add_parser("errors", help="Run multi-box greedy top-K error analysis")
    p_err.add_argument("--gt", type=Path, required=True)
    p_err.add_argument("--preds", type=Path, nargs="+", required=True)
    p_err.add_argument("--classes", type=Path, required=True)
    p_err.add_argument("--match-iou", type=float, default=DEFAULT_MATCH_IOU)
    p_err.add_argument("--nms-iou", type=float, default=DEFAULT_NMS_IOU)
    p_err.add_argument("--score-min", type=float, default=DEFAULT_SCORE_MIN)
    p_err.add_argument("--display-score", type=float, default=DEFAULT_DISPLAY_SCORE)
    p_err.add_argument("--mutual-rate-pct", type=float, default=DEFAULT_MUTUAL_RATE_PCT)
    p_err.add_argument("--min-pair-count", type=int, default=2)
    p_err.add_argument("--merge-aliases", type=Path, default=None, help="Optional JSON alias map for merge simulation")
    p_err.add_argument("--out", type=Path, default=None, help="Write Markdown report")
    p_err.add_argument("--json-out", type=Path, default=None, help="Write JSON report")
    p_err.set_defaults(func=cmd_errors)

    p_aug = sub.add_parser("augment", help="Generate multi-object mosaic/copy-paste augmented COCO dataset")
    p_aug.add_argument("--coco", type=Path, required=True)
    p_aug.add_argument("--img-dir", type=Path, required=True)
    p_aug.add_argument("--out", type=Path, required=True)
    p_aug.add_argument("--count", type=int, default=8)
    p_aug.add_argument("--seed", type=int, default=42)
    p_aug.set_defaults(func=cmd_augment)

    p_web = sub.add_parser("web", help="Launch local interactive audit & error-analysis UI")
    p_web.add_argument("--demo-dir", type=Path, default=Path("demo/generated"))
    p_web.add_argument("--host", default="127.0.0.1")
    p_web.add_argument("--port", type=int, default=8765)
    p_web.set_defaults(func=cmd_web)

    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
