from __future__ import annotations

import numpy as np
from PIL import Image

from vision_det_audit.augment import (
    Sample,
    apply_capture_degradation,
    compose_copy_paste,
    compose_table_mosaic,
    verify_bbox_invariants,
)


def _sample(color: tuple[int, int, int], box: list[float], cid: int, size: int = 320) -> Sample:
    return Sample(
        image=Image.new("RGB", (size, size), color),
        boxes_xywh=np.array([box], dtype=np.float64),
        category_ids=np.array([cid], dtype=np.int64),
    )


def test_mosaic_and_copy_paste_preserve_invariants():
    samples = [
        _sample((210, 80, 60), [30, 30, 220, 220], 0),
        _sample((60, 190, 90), [40, 40, 210, 210], 1),
        _sample((70, 90, 210), [35, 35, 220, 220], 2),
        _sample((220, 200, 70), [40, 40, 200, 200], 3),
    ]
    rng = np.random.default_rng(7)
    out4, meta4 = compose_table_mosaic(samples, rng)
    verify_bbox_invariants(out4)
    assert meta4["layout"] == "2x2"
    assert sorted(out4.category_ids.tolist()) == [0, 1, 2, 3]

    host = _sample((230, 225, 220), [10, 10, 130, 130], 0, size=640)
    donor = _sample((200, 60, 60), [60, 60, 180, 180], 1, size=320)
    pasted, meta_cp = compose_copy_paste(host, [donor], rng, max_pastes=1)
    verify_bbox_invariants(pasted)
    assert meta_cp["pasted"] == 1
    assert pasted.category_ids.tolist() == [0, 1]


def test_capture_degradation_is_deterministic():
    s = _sample((130, 140, 150), [40, 40, 200, 200], 2)
    out1, tags1 = apply_capture_degradation(s, np.random.default_rng(123))
    out2, tags2 = apply_capture_degradation(s, np.random.default_rng(123))
    assert tags1 == tags2
    np.testing.assert_array_equal(np.asarray(out1.image), np.asarray(out2.image))
    verify_bbox_invariants(out1)
