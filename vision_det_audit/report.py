"""Markdown report renderers for dataset audit and multi-box error analysis."""
from __future__ import annotations


def render_audit_markdown(audit: dict) -> str:
    lines = [
        "# Multi-Source Dataset Audit Report",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Rows total | {audit['rows_total']:,} |",
        f"| Invalid geometry rows | {audit['rows_invalid']:,} |",
        f"| Unique valid hashes | {audit['unique_hashes_valid']:,} |",
        f"| Kept clean rows | {audit['rows_kept']:,} |",
        f"| Same-class duplicates removed | {audit['same_class_deduped_rows']:,} |",
        f"| Cross-class conflict groups quarantined (IoU >= {audit['conflict_iou_threshold']:.2f}) | {audit['cross_class_conflict_groups']:,} ({audit['cross_class_conflict_rows']:,} rows) |",
        f"| Disjoint multi-label groups (review) | {audit['disjoint_multi_label_groups']:,} |",
        f"| Active classes | {audit['active_classes']:,} |",
        "",
    ]
    if audit["top_conflict_pairs"]:
        lines += [
            "## Quarantined Cross-Class Conflict Pairs",
            "",
            "| Label A | Label B | Quarantined Groups |",
            "|---|---|---:|",
        ]
        for p in audit["top_conflict_pairs"]:
            lines.append(f"| `{p['label_a']}` | `{p['label_b']}` | {p['count']:,} |")
        lines.append("")
    if audit.get("sampling"):
        s = audit["sampling"]
        lines += [
            f"## Water-Filling Balanced Cap (`cap={s['cap_per_class']}`)",
            "",
            f"- Total class assignments: **{s['class_assignments_before']:,} -> {s['class_assignments_after']:,}**",
            "",
        ]
    return "\n".join(lines)


def render_error_markdown(summary: dict) -> str:
    ov = summary["overall_pct"]
    lines = [
        "# Multi-Box Object Detection Error Report",
        "",
        "| Images | Multi-Box Images | GT Instances | Box Recall (%) | Top-1 (%) | Top-3 (%) | Top-5 (%) | Class-Mean Top-1 (%) | Extra FP (>=0.30) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| {summary['images_evaluated']:,} | {summary['multibox_images']:,} | {summary['gt_instances']:,} | "
        f"{ov['top1'] if False else summary['box_recall_pct']:.2f} | {ov['top1']:.2f} | {ov['top3']:.2f} | "
        f"{ov['top5']:.2f} | {ov['class_mean_top1']:.2f} | {summary['extra_fp_at_display']:,} |",
        "",
        "## Breakdown by Source",
        "",
        "| Source | Instances | Box Recall (%) | Top-1 (%) | Top-3 (%) | Suspects |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for src, blk in summary["by_source"].items():
        if blk is None:
            continue
        lines.append(
            f"| `{src}` | {blk['instances']:,} | {blk['box_recall_pct']:.2f} | {blk['top1_pct']:.2f} | "
            f"{blk['top3_pct']:.2f} | {blk['suspects']:,} |"
        )
    lines.append("")

    if summary["mutual_clusters"]:
        lines += [
            "## Mutual Confusion Clusters (Merge Candidates, `approved=false`)",
            "",
            "| Canonical Proposal | Members | Instances | Own Top-1 Before (%) | Own Top-1 After (%) | Overall Gain (+pp) |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for cl in summary["mutual_clusters"]:
            lines.append(
                f"| `{cl['canonical_name']}` | {', '.join(f'`{n}`' for n in cl['names'])} | {cl['instances']:,} | "
                f"{cl['top1_before_pct']:.2f} | {cl['top1_after_pct']:.2f} | +{cl['overall_gain_pp']:.2f} |"
            )
        lines.append(f"| **Total** | | | | | **+{summary['mutual_clusters_total_gain_pp']:.2f}** |")
        lines.append("")

    if summary["label_suspects"]:
        lines += [
            "## High-Confidence Label Suspects (GT outside Top-5, Score >= Pred1 Mean)",
            "",
            "| Image ID | Source | GT Label | Pred1 Label | Score | Pred1 Correct Mean |",
            "|---|---|---|---|---:|---:|",
        ]
        for s in summary["label_suspects"]:
            lines.append(
                f"| `{s['image_id']}` | `{s['source']}` | `{s['gt_name']}` | `{s['pred1_name']}` | "
                f"{s['query_score']:.3f} | {s['pred1_reference_mean']:.3f} |"
            )
        lines.append("")
    return "\n".join(lines)
