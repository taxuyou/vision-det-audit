#!/usr/bin/env python3
"""Build deterministic synthetic multi-source COCO dataset + predictions for vision-det-audit demos & tests."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

CLASSES = [
    ("C01", "kimchi_stew", (196, 62, 47), (235, 224, 210)),
    ("C02", "kimchi_soup", (212, 82, 54), (242, 234, 224)),
    ("C03", "steamed_rice", (245, 243, 238), (218, 214, 206)),
    ("C04", "egg_roll", (234, 189, 76), (242, 238, 228)),
    ("C05", "cocoa", (98, 56, 39), (234, 228, 220)),
    ("C06", "hot_chocolate", (86, 48, 34), (236, 231, 224)),
    ("C07", "grilled_fish", (168, 126, 86), (232, 236, 242)),
    ("C08", "iced_americano", (68, 44, 30), (222, 232, 240)),
]

DISH_SPECS = {name: (fill, rim) for _, name, fill, rim in CLASSES}
NAME_TO_ID = {name: idx for idx, (_, name, _, _) in enumerate(CLASSES)}


def render_table_scene(items: list[tuple[str, list[float]]], *, bg_rgb: tuple[int, int, int] = (232, 223, 210), size: int = 640) -> Image.Image:
    """Render a clean stylized tabletop scene with bowls/plates matching exact GT boxes."""
    img = Image.new("RGB", (size, size), bg_rgb)
    draw = ImageDraw.Draw(img)
    # Subtle wood table grain lines
    for y in range(0, size, 24):
        shade = (max(0, bg_rgb[0] - 8), max(0, bg_rgb[1] - 8), max(0, bg_rgb[2] - 7))
        draw.line([(0, y), (size, y)], fill=shade, width=1)

    for dish_name, box in items:
        x, y, w, h = box
        fill, rim = DISH_SPECS[dish_name]
        # Drop shadow
        draw.ellipse([x + 6, y + 8, x + w + 4, y + h + 6], fill=(196, 188, 178))
        # Outer bowl/plate rim
        draw.ellipse([x, y, x + w, y + h], fill=rim, outline=(165, 158, 148), width=3)
        pad_x, pad_y = max(10, int(w * 0.12)), max(10, int(h * 0.12))
        # Food interior
        draw.ellipse([x + pad_x, y + pad_y, x + w - pad_x, y + h - pad_y], fill=fill)
        # Garnish / texture accents so scenes look visibly distinct
        cx, cy = x + w / 2, y + h / 2
        if dish_name in ("kimchi_stew", "kimchi_soup"):
            for dx, dy in [(-24, -14), (18, -10), (-8, 18), (22, 16)]:
                draw.rectangle([cx + dx - 10, cy + dy - 6, cx + dx + 10, cy + dy + 6], fill=(246, 238, 220))
            draw.ellipse([cx - 6, cy - 6, cx + 10, cy + 8], fill=(64, 148, 72))
        elif dish_name == "egg_roll":
            for k in range(-2, 3):
                rx = cx + k * (w * 0.13)
                draw.rounded_rectangle([rx - 14, cy - 26, rx + 14, cy + 26], radius=6, fill=(246, 206, 88), outline=(214, 166, 52), width=2)
        elif dish_name == "grilled_fish":
            draw.ellipse([x + pad_x + 8, cy - h * 0.16, x + w - pad_x - 8, cy + h * 0.16], fill=(154, 114, 76), outline=(112, 82, 54), width=2)
            for k in range(-2, 3):
                draw.line([(cx + k * 22, cy - 16), (cx + k * 22 + 8, cy + 16)], fill=(102, 72, 48), width=2)
        elif dish_name in ("cocoa", "hot_chocolate", "iced_americano"):
            draw.ellipse([cx - 18, cy - 18, cx + 18, cy + 18], fill=(min(255, fill[0] + 28), min(255, fill[1] + 24), min(255, fill[2] + 20)))
    return img


def build_demo(out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    classes_doc = {
        "schema": "vision-det-classes-v1",
        "num_classes": len(CLASSES),
        "codes": {code: idx for idx, (code, _, _, _) in enumerate(CLASSES)},
        "names": {code: name for code, name, _, _ in CLASSES},
    }
    (out_dir / "classes.json").write_text(json.dumps(classes_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 12 curated validation scenes covering:
    # - multi-box exact hits (s01)
    # - mutual confusion cluster: kimchi_stew <-> kimchi_soup (s02, s03, s04, s05)
    # - label suspect: visually iced_americano, GT wrongly tagged grilled_fish (s06)
    # - cross-class high-IoU conflict scene in manifest + evaluation: cocoa <-> hot_chocolate (s07, s09, s10, s11)
    # - extra high-score FP & box miss (s08)
    # - clean reference iced_americano & grilled_fish (s12)
    scenes = [
        {
            "id": "s01", "source": "src_a", "title": "s01 · 3접시 한 상 정상 탐지 (Box Recall 100%, Top-1 100%)",
            "note": "밥·계란말이·생선구이 3접시가 모두 IoU 0.90 이상으로 1:1 매칭되어 Top-1 정답 처리됩니다.",
            "render": [("steamed_rice", [60, 70, 210, 210]), ("egg_roll", [340, 80, 220, 190]), ("grilled_fish", [170, 340, 310, 210])],
            "gt": [("steamed_rice", [60, 70, 210, 210]), ("egg_roll", [340, 80, 220, 190]), ("grilled_fish", [170, 340, 310, 210])],
            "queries": [
                ([64, 74, 266, 276], ["steamed_rice", "egg_roll", "kimchi_stew", "grilled_fish", "cocoa"], [0.94, 0.03, 0.01, 0.008, 0.005]),
                ([345, 84, 556, 266], ["egg_roll", "grilled_fish", "steamed_rice", "kimchi_stew", "cocoa"], [0.91, 0.04, 0.02, 0.01, 0.004]),
                ([176, 346, 474, 544], ["grilled_fish", "egg_roll", "kimchi_stew", "steamed_rice", "cocoa"], [0.89, 0.05, 0.02, 0.01, 0.005]),
                # Near-duplicate query over steamed_rice (suppressed by NMS 0.7)
                ([66, 75, 265, 275], ["kimchi_stew", "steamed_rice", "egg_roll", "grilled_fish", "cocoa"], [0.71, 0.12, 0.05, 0.02, 0.01]),
            ],
        },
        {
            "id": "s02", "source": "src_a", "title": "s02 · 상호 혼동 쌍 감지 (kimchi_stew ↔ kimchi_soup)",
            "note": "김치찌개 상자는 IoU 0.91로 정확히 찾았지만 1순위가 김치국(kimchi_soup)으로 예측됩니다. 병합 시뮬레이션을 켜면 Top-1이 즉시 개선됩니다.",
            "render": [("kimchi_stew", [65, 95, 240, 230]), ("steamed_rice", [360, 105, 200, 200]), ("egg_roll", [245, 420, 230, 165])],
            "gt": [("kimchi_stew", [65, 95, 240, 230]), ("steamed_rice", [360, 105, 200, 200]), ("egg_roll", [245, 420, 230, 165])],
            "queries": [
                ([71, 100, 299, 319], ["kimchi_soup", "kimchi_stew", "grilled_fish", "egg_roll", "steamed_rice"], [0.76, 0.68, 0.04, 0.02, 0.01]),
                ([364, 109, 556, 301], ["steamed_rice", "egg_roll", "kimchi_stew", "kimchi_soup", "cocoa"], [0.93, 0.03, 0.01, 0.008, 0.004]),
                ([249, 425, 469, 581], ["egg_roll", "grilled_fish", "steamed_rice", "kimchi_stew", "cocoa"], [0.88, 0.05, 0.02, 0.01, 0.005]),
            ],
        },
        {
            "id": "s03", "source": "src_b", "title": "s03 · 상호 혼동 역방향 (kimchi_soup → kimchi_stew)",
            "note": "반대로 김치국(kimchi_soup)을 김치찌개(kimchi_stew)로 예측해 양방향 >=10% 상호 혼동 클러스터를 형성합니다.",
            "render": [("kimchi_soup", [160, 150, 310, 300])],
            "gt": [("kimchi_soup", [160, 150, 310, 300])],
            "queries": [
                ([168, 156, 462, 444], ["kimchi_stew", "kimchi_soup", "grilled_fish", "egg_roll", "steamed_rice"], [0.79, 0.65, 0.03, 0.02, 0.01]),
            ],
        },
        {
            "id": "s04", "source": "src_a", "title": "s04 · kimchi_stew 정상 + 혼동 쌍 근거",
            "note": "김치찌개 정상 예측과 혼동 예측이 섞여 상호 혼동률을 구성합니다.",
            "render": [("kimchi_stew", [150, 140, 320, 310])],
            "gt": [("kimchi_stew", [150, 140, 320, 310])],
            "queries": [
                ([156, 148, 464, 442], ["kimchi_soup", "kimchi_stew", "grilled_fish", "egg_roll", "steamed_rice"], [0.74, 0.69, 0.04, 0.02, 0.01]),
            ],
        },
        {
            "id": "s05", "source": "src_b", "title": "s05 · kimchi_soup 역방향 혼동 2건째",
            "note": "양방향 최소 2건 조건을 만족시켜 자동 병합 후보(approved=false)로 제안됩니다.",
            "render": [("kimchi_soup", [170, 160, 290, 280])],
            "gt": [("kimchi_soup", [170, 160, 290, 280])],
            "queries": [
                ([176, 165, 454, 434], ["kimchi_stew", "kimchi_soup", "egg_roll", "grilled_fish", "steamed_rice"], [0.77, 0.66, 0.03, 0.02, 0.01]),
            ],
        },
        {
            "id": "s06", "source": "src_b", "title": "s06 · 라벨 의심 후보 (GT가 Top-5 밖 · 고신뢰 예측)",
            "note": "실제 이미지는 iced_americano인데 GT가 grilled_fish로 잘못 라벨링된 사례입니다. 예측 점수(0.95)가 iced_americano 정답 평균(0.89) 이상이고 GT가 Top-5 밖이라 label_suspect로 자동 탐지됩니다.",
            "render": [("iced_americano", [185, 165, 260, 280])],
            "gt": [("grilled_fish", [185, 165, 260, 280])],
            "queries": [
                ([190, 170, 440, 440], ["iced_americano", "cocoa", "hot_chocolate", "kimchi_stew", "kimchi_soup"], [0.95, 0.14, 0.11, 0.02, 0.01]),
            ],
        },
        {
            "id": "s07", "source": "src_b", "title": "s07 · 동일 해시 고IoU 교차 충돌 (cocoa ↔ hot_chocolate)",
            "note": "매니페스트 감사에서 같은 사진·같은 컵(IoU 0.96)에 cocoa와 hot_chocolate가 동시에 붙어 격리(quarantined)되고, 평가에서도 상호 혼동으로 나타납니다.",
            "render": [("cocoa", [180, 170, 270, 270])],
            "gt": [("cocoa", [180, 170, 270, 270])],
            "queries": [
                ([186, 176, 444, 434], ["hot_chocolate", "cocoa", "iced_americano", "egg_roll", "steamed_rice"], [0.81, 0.72, 0.06, 0.02, 0.01]),
            ],
        },
        {
            "id": "s08", "source": "src_c", "title": "s08 · 박스 미매칭 + 추가 오탐(Extra FP ≥ 0.30)",
            "note": "정답 상자(grilled_fish)를 IoU < 0.5로 놓치고 빈 테이블 영역에 점수 0.58 오탐 박스가 발생한 사례입니다.",
            "render": [("grilled_fish", [70, 180, 250, 190]), ("steamed_rice", [370, 200, 190, 190])],
            "gt": [("grilled_fish", [70, 180, 250, 190]), ("steamed_rice", [370, 200, 190, 190])],
            "queries": [
                ([375, 204, 555, 386], ["steamed_rice", "egg_roll", "grilled_fish", "kimchi_stew", "cocoa"], [0.92, 0.03, 0.02, 0.01, 0.005]),
                # Shifted / missed box on grilled_fish (IoU < 0.3) -> unmatched GT + extra FP (>=0.30)
                ([20, 410, 240, 580], ["egg_roll", "grilled_fish", "steamed_rice", "kimchi_stew", "cocoa"], [0.58, 0.12, 0.04, 0.02, 0.01]),
            ],
        },
        {
            "id": "s09", "source": "src_c", "title": "s09 · hot_chocolate → cocoa 역방향 혼동",
            "note": "cocoa ↔ hot_chocolate 상호 혼동 근거 1건.",
            "render": [("hot_chocolate", [190, 180, 260, 260])],
            "gt": [("hot_chocolate", [190, 180, 260, 260])],
            "queries": [
                ([195, 185, 445, 435], ["cocoa", "hot_chocolate", "iced_americano", "egg_roll", "steamed_rice"], [0.80, 0.71, 0.05, 0.02, 0.01]),
            ],
        },
        {
            "id": "s10", "source": "src_b", "title": "s10 · cocoa → hot_chocolate 혼동 2건째",
            "note": "cocoa ↔ hot_chocolate 상호 혼동 근거 2건.",
            "render": [("cocoa", [175, 165, 280, 280])],
            "gt": [("cocoa", [175, 165, 280, 280])],
            "queries": [
                ([180, 170, 450, 440], ["hot_chocolate", "cocoa", "iced_americano", "egg_roll", "steamed_rice"], [0.78, 0.73, 0.04, 0.02, 0.01]),
            ],
        },
        {
            "id": "s11", "source": "src_c", "title": "s11 · hot_chocolate → cocoa 역방향 혼동 2건째",
            "note": "cocoa ↔ hot_chocolate 양방향 2건 클러스터 확정.",
            "render": [("hot_chocolate", [185, 175, 265, 265])],
            "gt": [("hot_chocolate", [185, 175, 265, 265])],
            "queries": [
                ([190, 180, 445, 435], ["cocoa", "hot_chocolate", "iced_americano", "egg_roll", "steamed_rice"], [0.79, 0.70, 0.05, 0.02, 0.01]),
            ],
        },
        {
            "id": "s12", "source": "src_a", "title": "s12 · 기준 정답 장면 (iced_americano + kimchi_stew + kimchi_soup)",
            "note": "각 클래스 정답 평균 점수 기준선(iced_americano 0.89 등)을 제공하는 정상 다중 접시 장면입니다.",
            "render": [("iced_americano", [60, 170, 170, 210]), ("kimchi_stew", [260, 100, 190, 190]), ("kimchi_soup", [360, 350, 200, 200])],
            "gt": [("iced_americano", [60, 170, 170, 210]), ("kimchi_stew", [260, 100, 190, 190]), ("kimchi_soup", [360, 350, 200, 200])],
            "queries": [
                ([64, 174, 226, 376], ["iced_americano", "cocoa", "hot_chocolate", "egg_roll", "steamed_rice"], [0.89, 0.04, 0.03, 0.01, 0.005]),
                ([264, 104, 446, 286], ["kimchi_stew", "kimchi_soup", "grilled_fish", "egg_roll", "steamed_rice"], [0.87, 0.15, 0.02, 0.01, 0.005]),
                ([365, 355, 555, 545], ["kimchi_soup", "kimchi_stew", "grilled_fish", "egg_roll", "steamed_rice"], [0.86, 0.14, 0.02, 0.01, 0.005]),
            ],
        },
    ]

    coco_images = []
    coco_anns = []
    manifest_rows = []
    scene_meta = []
    pred_ids, pred_boxes, pred_labels, pred_scores, pred_orig = [], [], [], [], []
    ann_id = 1
    max_q = 6

    for idx, sc in enumerate(scenes):
        fname = f"{sc['id']}.png"
        im = render_table_scene(sc["render"])
        im_path = img_dir / fname
        im.save(im_path, format="PNG")
        img_sha = hashlib.sha256(im_path.read_bytes()).hexdigest()[:24]

        coco_images.append({"id": sc["id"], "file_name": fname, "source": sc["source"], "width": 640, "height": 640})
        for dish_name, box in sc["gt"]:
            coco_anns.append({
                "id": ann_id,
                "image_id": sc["id"],
                "category_id": NAME_TO_ID[dish_name],
                "bbox": box,
                "area": box[2] * box[3],
                "iscrowd": 0,
            })
            ann_id += 1

        manifest_rows.append({
            "row_id": f"{sc['source']}_{sc['id']}",
            "source": sc["source"],
            "image_sha256": img_sha,
            "width": 640,
            "height": 640,
            "boxes_xywh": [b for _, b in sc["gt"]],
            "labels": [n for n, _ in sc["gt"]],
            "file_name": fname,
        })

        qb = np.zeros((max_q, 4), dtype=np.float32)
        ql = np.zeros((max_q, 5), dtype=np.int16)
        qs = np.zeros((max_q, 5), dtype=np.float32)
        for qi, (b_xyxy, labs, scs) in enumerate(sc["queries"]):
            qb[qi] = b_xyxy
            ql[qi] = [NAME_TO_ID[n] for n in labs]
            qs[qi] = scs
        pred_ids.append(sc["id"])
        pred_boxes.append(qb)
        pred_labels.append(ql)
        pred_scores.append(qs)
        pred_orig.append([640, 640])
        scene_meta.append({"id": sc["id"], "source": sc["source"], "title": sc["title"], "note": sc["note"], "image_sha256": img_sha})

    # Add intentional manifest anomalies for dataset_audit showcase:
    # 1) Same-class duplicate of s01 across src_c -> deduped cleanly
    s01_sha = scene_meta[0]["image_sha256"]
    manifest_rows.append({
        "row_id": "src_c_s01_dup",
        "source": "src_c",
        "image_sha256": s01_sha,
        "width": 640,
        "height": 640,
        "boxes_xywh": [[60, 70, 210, 210], [340, 80, 220, 190], [170, 340, 310, 210]],
        "labels": ["steamed_rice", "egg_roll", "grilled_fish"],
        "file_name": "s01.png",
    })
    # 2) Cross-class high-IoU conflict on s07 (exact same cup labeled hot_chocolate vs cocoa, IoU=0.93)
    s07_sha = scene_meta[6]["image_sha256"]
    manifest_rows.append({
        "row_id": "src_c_s07_conflict",
        "source": "src_c",
        "image_sha256": s07_sha,
        "width": 640,
        "height": 640,
        "boxes_xywh": [[185, 174, 264, 264]],
        "labels": ["hot_chocolate"],
        "file_name": "s07.png",
    })
    # 3) Second cross-class high-IoU conflict on s03 (kimchi_stew vs kimchi_soup, IoU=0.91)
    s03_sha = scene_meta[2]["image_sha256"]
    manifest_rows.append({
        "row_id": "src_a_s03_conflict",
        "source": "src_a",
        "image_sha256": s03_sha,
        "width": 640,
        "height": 640,
        "boxes_xywh": [[165, 155, 302, 292]],
        "labels": ["kimchi_stew"],
        "file_name": "s03.png",
    })
    # 4) Disjoint multi-label duplicate (same image hash, non-overlapping boxes IoU=0.00 -> review mergeable)
    s05_sha = scene_meta[4]["image_sha256"]
    manifest_rows.append({
        "row_id": "src_a_s05_disjoint",
        "source": "src_a",
        "image_sha256": s05_sha,
        "width": 640,
        "height": 640,
        "boxes_xywh": [[20, 20, 110, 110]],
        "labels": ["egg_roll"],
        "file_name": "s05.png",
    })
    # 5) Out-of-bounds invalid box row
    manifest_rows.append({
        "row_id": "src_c_bad_box",
        "source": "src_c",
        "image_sha256": "deadbeef0000000000000001",
        "width": 640,
        "height": 640,
        "boxes_xywh": [[580, 580, 120, 120]],
        "labels": ["steamed_rice"],
        "file_name": "missing.png",
    })

    (out_dir / "instances_val.json").write_text(
        json.dumps({
            "info": {"description": "vision-det-audit synthetic demo dataset"},
            "images": coco_images,
            "annotations": coco_anns,
            "categories": [{"id": i, "name": name} for i, (_, name, _, _) in enumerate(CLASSES)],
        }, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "manifest.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in manifest_rows) + "\n",
        encoding="utf-8",
    )
    (out_dir / "scenes.json").write_text(json.dumps(scene_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    np.savez(
        out_dir / "preds_val.npz",
        schema=np.array("vision-det-preds-v1"),
        image_ids=np.array(pred_ids, dtype=str),
        query_boxes=np.stack(pred_boxes, axis=0),
        top_labels=np.stack(pred_labels, axis=0),
        top_scores=np.stack(pred_scores, axis=0),
        orig_sizes=np.array(pred_orig, dtype=np.int32),
    )
    return {"scenes": len(scenes), "manifest_rows": len(manifest_rows), "out_dir": str(out_dir)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("demo/generated"))
    args = ap.parse_args()
    res = build_demo(args.out)
    print(f"Built synthetic demo: {res['scenes']} scenes, {res['manifest_rows']} manifest rows -> {res['out_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
