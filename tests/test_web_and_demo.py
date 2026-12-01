from __future__ import annotations

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from demo.build_demo_data import build_demo
from vision_det_audit.cli import main as cli_main
from vision_det_audit.web import make_handler


def test_demo_cli_and_web_endpoints(tmp_path: Path):
    demo_dir = tmp_path / "demo_gen"
    build_demo(demo_dir)

    audit_md = tmp_path / "audit.md"
    err_md = tmp_path / "err.md"
    aug_dir = tmp_path / "aug"
    assert cli_main(["audit", "--manifest", str(demo_dir / "manifest.jsonl"), "--cap", "5", "--out", str(audit_md)]) == 0
    assert cli_main([
        "errors",
        "--gt", str(demo_dir / "instances_val.json"),
        "--preds", str(demo_dir / "preds_val.npz"),
        "--classes", str(demo_dir / "classes.json"),
        "--out", str(err_md),
    ]) == 0
    assert cli_main([
        "augment",
        "--coco", str(demo_dir / "instances_val.json"),
        "--img-dir", str(demo_dir / "images"),
        "--out", str(aug_dir),
        "--count", "4",
        "--seed", "42",
    ]) == 0
    assert "Quarantined Cross-Class Conflict Pairs" in audit_md.read_text(encoding="utf-8")
    assert "Mutual Confusion Clusters" in err_md.read_text(encoding="utf-8")

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(demo_dir))
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        scenes = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/scenes").read().decode("utf-8"))
        assert len(scenes) == 12
        r_s02_off = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/evaluate?scene=s02&merge=0").read().decode("utf-8"))
        r_s02_on = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/evaluate?scene=s02&merge=1").read().decode("utf-8"))
        assert r_s02_off["verdict"] == "mutual_confusion"
        assert r_s02_on["verdict"] == "merged_top1_ok"
        assert r_s02_on["overall_now"]["top1"] > r_s02_off["overall_now"]["top1"]

        r_s06 = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/evaluate?scene=s06").read().decode("utf-8"))
        assert r_s06["verdict"] == "label_suspect"
        r_s07 = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/evaluate?scene=s07").read().decode("utf-8"))
        assert r_s07["verdict"] == "conflict_quarantined"
    finally:
        httpd.shutdown()
        httpd.server_close()
