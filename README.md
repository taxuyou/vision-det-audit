# vision-det-audit

다중 원천 COCO 객체 탐지 데이터셋의 라벨 충돌을 격리하고, 다중 상자 Greedy 매칭 기반 오류 구조(상호 혼동 묶음 · 라벨 의심 후보)와 증강 박스 불변식을 검증하는 도구입니다.

English: Multi-source COCO object-detection audit toolkit — high-IoU cross-class conflict quarantine, multi-box greedy top-K error analysis (mutual confusion clusters & label-suspect detection), and table-mosaic/copy-paste augmentation invariant checks.

![웹 화면: s01 다중 접시 정상 탐지 → s02 상호 혼동 쌍(kimchi_stew↔kimchi_soup)에서 병합 시뮬레이션을 켜면 Top-1이 47.4%에서 89.5%(+42.1%p)로 오르고 → s06 라벨 의심 후보와 s07 동일 해시 고IoU 교차 충돌 격리를 확인하는 모습](docs/demo.gif)

## 예: 상자는 95% 맞는데 Top-1이 47%인 이유

대규모 다중 원천 객체 탐지 데이터셋을 합치다 보면 모델 구조보다 **데이터 충돌 · 클래스 정의 혼동 · 단일 객체 편향**이 먼저 천장을 막습니다. 데모 12장(19 GT 인스턴스 · 매니페스트 17행)을 감사하면 세 가지 원인이 분리됩니다.

| 구분 | 사례 | 판정 | 조치 |
|---|---|---|---|
| **고IoU 교차 충돌** | `s07` 동일 이미지 해시·같은 컵(`IoU 0.96`)에 `cocoa`와 `hot_chocolate` 공존 | `conflict_quarantined` | 학습셋에서 자동 격리 |
| **양방향 상호 혼동** | `s02` 상자는 `IoU 0.90`으로 맞췄지만 `kimchi_stew ↔ kimchi_soup` 상호 오분류 | `mutual_confusion` | 사람 검토용 병합 후보(`approved=false`) 제안 (`+21.1%p`) |
| **라벨 의심 후보** | `s06` GT(`grilled_fish`)가 Top-5 밖인데 `iced_americano` 예측 점수(`0.95`) ≥ 정답 평균(`0.89`) | `label_suspect` | 라벨 검수 도구(CVAT / Label Studio)용 리스트 출력 |

> 데모 수치(`Box Recall 94.7%`, `Top-1 47.4% → 89.5%`)는 의도적으로 정상·혼동·충돌·오라벨 사례를 섞어 만든 합성 12장 기준이며 실제 모델 벤치마크가 아닙니다.

## 핵심 기능 3가지

1. **다중 원천 매니페스트 감사 (`audit`)**
   - 좌표 범위·면적 위반(`x+w > W`, `w <= 0`) 사전 제거
   - `image_sha256` 동일 해시 중복을 **동일 클래스 중복(자동 정리)** / **고IoU 교차 충돌(`IoU >= 0.10`, 자동 격리)** / **비겹침 다중 객체(`IoU < 0.10`, 검토 후보)**로 분리
   - 불균형한 다중 원천 클래스를 균등 배분하는 **워터필링(water-filling) 상한 샘플러(`--cap`)**
2. **다중 상자 Greedy Top-K 오류 분석 (`errors`)**
   - 클래스 무관 질의 NMS(`nms_iou=0.70`) + 점수 하한(`score_min=0.01`) + 1:1 Greedy 매칭(`match_iou=0.50`) + 기준 이상 추가 오탐(`extra_fp >= 0.30`) 집계
   - 양방향 혼동률(`>= 10%`) 연결 요소로 **상호 혼동 묶음**과 병합 시 기대 Top-1 상승폭(`+pp`) 자동 산출 (`approved=false` 게이트 유지)
   - GT가 Top-5 밖이고 예측 1순위 점수가 해당 클래스 정답 평균 이상인 **라벨 의심 후보** 추출
3. **한 상차림 증강 + 박스 불변식 검증 (`augment`)**
   - 단일 객체 이미지를 2×2 / 1×2 **Table Mosaic**과 비겹침 타원형 페더링 **Copy-Paste(`IoU <= 0.05`)**로 다중 객체 장면에 맞게 합성
   - 색온도·노출/감마·방향성 그림자·센서 노이즈·JPEG 압축 열화 적용 후 모든 출력 상자의 경계·가시면적 불변식(`verify_bbox_invariants`) 검증

## 빠른 시작

```bash
pip install -e .                              # 의존성: numpy, Pillow
python demo/build_demo_data.py --out demo/generated

# 1) 다중 원천 매니페스트 감사 (중복 제거 · 충돌 격리 · 워터필링)
python -m vision_det_audit audit \
  --manifest demo/generated/manifest.jsonl --cap 5 --out report.md

# 2) 다중 상자 Greedy Top-K 오류 분석 (상호 혼동 묶음 · 라벨 의심 후보)
python -m vision_det_audit errors \
  --gt demo/generated/instances_val.json \
  --preds demo/generated/preds_val.npz \
  --classes demo/generated/classes.json --out error_report.md

# 3) 한 상차림 Mosaic / Copy-Paste 증강 + 불변식 검증
python -m vision_det_audit augment \
  --coco demo/generated/instances_val.json \
  --img-dir demo/generated/images --out demo/generated/aug_out --count 6 --seed 42

# 4) 로컬 인터랙티브 웹 UI 실행
python -m vision_det_audit web --demo-dir demo/generated --port 8765
```

전체 리포트 예시: [demo/sample_audit_report.md](demo/sample_audit_report.md) · [demo/sample_error_report.md](demo/sample_error_report.md)

<details>
<summary>CLI 출력 예시</summary>

```text
$ python -m vision_det_audit audit --manifest demo/generated/manifest.jsonl --cap 5 --out report.md
Audited 17 rows (12 unique valid hashes)
  kept=9  same_class_deduped=1  conflicts_quarantined=2  disjoint_review=1  invalid=1

$ python -m vision_det_audit errors --gt demo/generated/instances_val.json --preds demo/generated/preds_val.npz --classes demo/generated/classes.json --out error_report.md
Evaluated 12 images (19 GT instances, 4 multi-box)
  box_recall=94.74%  top1=47.37%  top3=89.47%  top5=89.47%  extra_fp=1
  mutual_clusters=2 (+42.11pp)  label_suspects=1

$ python -m vision_det_audit augment --coco demo/generated/instances_val.json --img-dir demo/generated/images --out demo/generated/aug_out --count 6 --seed 42
Augmented 6 images (27 boxes) avg_boxes=1.58->4.50 invariants_passed=True
```

</details>

## 테스트 및 데모 GIF 재생성

```bash
pip install -e ".[test]"
python -m pytest -v

# docs/demo.gif 재생성 (Playwright + Pillow)
NODE_MODULES=/path/to/node_modules scripts/demo/record.sh
```
