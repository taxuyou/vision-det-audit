"""Minimal stdlib HTTP server for the interactive vision-det-audit inspection UI."""
from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from vision_det_audit.dataset_audit import audit_manifest, load_manifest_jsonl
from vision_det_audit.error_analysis import analyze_errors, load_classes, load_coco_gt, load_predictions_npz

STATIC_HTML = Path(__file__).resolve().parent / "static" / "index.html"


def make_handler(demo_dir: Path):
    classes = load_classes(demo_dir / "classes.json")
    gt = load_coco_gt(demo_dir / "instances_val.json", len(classes.vocab))
    preds = load_predictions_npz([demo_dir / "preds_val.npz"], gt, len(classes.vocab))
    manifest_rows = load_manifest_jsonl(demo_dir / "manifest.jsonl")
    scenes = json.loads((demo_dir / "scenes.json").read_text(encoding="utf-8"))
    scene_by_id = {s["id"]: s for s in scenes}
    img_dir = demo_dir / "images"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:  # silence noisy access logs during demo/tests
            return

        def _send_json(self, payload: dict | list, status: int = 200) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                raw = STATIC_HTML.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if parsed.path == "/api/scenes":
                self._send_json(scenes)
                return

            if parsed.path.startswith("/images/"):
                name = Path(parsed.path).name
                target = img_dir / name
                if not target.is_file():
                    self.send_error(404)
                    return
                raw = target.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if parsed.path == "/api/evaluate":
                qs = parse_qs(parsed.query)
                scene_id = qs.get("scene", [scenes[0]["id"]])[0]
                match_iou = float(qs.get("match_iou", ["0.5"])[0])
                nms_iou = float(qs.get("nms_iou", ["0.7"])[0])
                apply_merge = qs.get("merge", ["0"])[0] == "1"

                base_err = analyze_errors(gt, preds, classes, match_iou=match_iou, nms_iou=nms_iou, min_pair_count=2)
                aliases = base_err["draft_merge_aliases"] if apply_merge else None
                cur_err = analyze_errors(
                    gt, preds, classes, match_iou=match_iou, nms_iou=nms_iou, min_pair_count=2, merge_aliases=aliases
                ) if apply_merge else base_err

                aud = audit_manifest(manifest_rows, conflict_iou=0.10)
                sc_meta = scene_by_id.get(scene_id, scenes[0])
                sc_hash = sc_meta["image_sha256"]
                conflicts = [c for c in aud["cross_class_conflicts"] if c["image_sha256"] == sc_hash]
                disjoints = [d for d in aud["disjoint_groups"] if d["image_sha256"] == sc_hash]

                detail = cur_err["per_image"].get(scene_id)
                insts = detail["instances"] if detail else []
                fps = detail["extra_fps"] if detail else []

                if conflicts:
                    verdict = "conflict_quarantined"
                    verdict_kind = "bad"
                    verdict_msg = f"동일 해시·고IoU({conflicts[0]['max_iou']:.2f}) 교차 라벨 충돌 → 학습 제외 격리"
                elif any(x["label_suspect"] for x in insts):
                    verdict = "label_suspect"
                    verdict_kind = "bad"
                    verdict_msg = "GT가 Top-5 밖이며 예측 신뢰도가 정답 평균 이상 → 라벨 오류 검수 대상"
                elif any(not x["matched"] for x in insts) or fps:
                    verdict = "box_mismatch_fp"
                    verdict_kind = "bad"
                    verdict_msg = "정답 상자 미매칭 또는 기준 점수(≥0.30) 이상 추가 오탐 발생"
                elif any(not x["hit_top1"] for x in insts):
                    verdict = "mutual_confusion"
                    verdict_kind = "warn"
                    verdict_msg = f"상자는 매칭됐으나 양방향 혼동 쌍 오분류 (병합 시 전체 +{base_err['mutual_clusters_total_gain_pp']:.1f}%p)"
                elif apply_merge:
                    verdict = "merged_top1_ok"
                    verdict_kind = "good"
                    verdict_msg = f"상호 혼동 묶음 병합 적용 → 전체 Top-1 {base_err['overall_pct']['top1']:.1f}% → {cur_err['overall_pct']['top1']:.1f}%"
                else:
                    verdict = "matched_top1"
                    verdict_kind = "good"
                    verdict_msg = "모든 정답 상자가 1:1 매칭되고 Top-1 분류까지 일치"

                self._send_json({
                    "scene": sc_meta,
                    "verdict": verdict,
                    "verdict_kind": verdict_kind,
                    "verdict_msg": verdict_msg,
                    "merge_applied": apply_merge,
                    "overall_before": base_err["overall_pct"],
                    "overall_now": cur_err["overall_pct"],
                    "box_recall_pct": cur_err["box_recall_pct"],
                    "extra_fp_total": cur_err["extra_fp_at_display"],
                    "mutual_clusters": base_err["mutual_clusters"],
                    "mutual_gain_pp": base_err["mutual_clusters_total_gain_pp"],
                    "dataset_audit": {
                        "rows_total": aud["rows_total"],
                        "rows_kept": aud["rows_kept"],
                        "same_class_deduped": aud["same_class_deduped_rows"],
                        "conflicts_quarantined": aud["cross_class_conflict_groups"],
                        "invalid_rows": aud["rows_invalid"],
                    },
                    "scene_conflicts": conflicts,
                    "scene_disjoints": disjoints,
                    "instances": insts,
                    "extra_fps": fps,
                })
                return

            self.send_error(404)

    return Handler


def serve(demo_dir: Path, *, host: str = "127.0.0.1", port: int = 8765) -> None:
    httpd = ThreadingHTTPServer((host, port), make_handler(demo_dir))
    print(f"Serving vision-det-audit on http://{host}:{port}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo-dir", type=Path, default=Path("demo/generated"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    serve(args.demo_dir, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
