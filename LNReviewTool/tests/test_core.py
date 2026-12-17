"""Non-GUI checks. Run with `python tests/test_core.py` (or pytest). Needs demo/ (scripts/make_demo_case.py)."""
import json
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from lnreview.core import candidates as C  # noqa: E402
from lnreview.io.iroi import read_iroi, roi_from_mask, roi_to_mask, write_iroi  # noqa: E402
from lnreview.io.volume import read_mask, read_volume  # noqa: E402

SAMPLE = os.path.join(ROOT, "samples", "LNSPlanner_sample_ROIs.iroi")
DEMO = os.path.join(ROOT, "demo")


def test_iroi_roundtrip_is_byte_identical():
    rois = read_iroi(SAMPLE)
    assert [r.name for r in rois] == ["V-1", "otf"]
    assert [len(r.voxels) for r in rois] == [3218, 5560]
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "rt.iroi")
        write_iroi(p, rois)
        assert open(p, "rb").read() == open(SAMPLE, "rb").read()


def test_mask_to_roi_keeps_vns_voxel_order():
    r = read_iroi(SAMPLE)[0]
    m = roi_to_mask(r, (400, 512, 512))
    r2 = roi_from_mask(m, "x")
    assert np.array_equal(r2.voxels, r.voxels)       # same voxels, same order as LNSPlanner wrote them
    assert r2.bounds() == ((120, 229, 231), (143, 262, 256))


def test_analyze_reader_matches_nifti():
    a = read_volume(os.path.join(DEMO, "ct.nii.gz"))
    b = read_volume(os.path.join(DEMO, "ct.hdr"))
    assert a.spacing == b.spacing and np.array_equal(a.array, b.array)


def test_extraction_full_vs_cropped_uint16():
    ct = read_volume(os.path.join(DEMO, "ct.nii.gz"))
    prob = read_mask(os.path.join(DEMO, "prob.nii.gz"))
    lab1, c1 = C.extract_from_prob(prob, ct.spacing, 0.5, 0.1)
    # the pipeline saves prob x 1000 as uint16 on a cropped grid
    bb = ((20, 170), (60, 200), (40, 220))
    sub = (prob[bb[0][0]:bb[0][1], bb[1][0]:bb[1][1], bb[2][0]:bb[2][1]] * 1000).round().astype(np.uint16)
    lab2, c2 = C.extract_from_prob(sub, ct.spacing, 0.5, 0.1, scale=1000.0,
                                   offset_zyx=(20, 60, 40), full_shape=ct.shape)
    assert len(c1) == len(c2) > 0
    assert np.array_equal(lab1 > 0, lab2 > 0)
    for a, b in zip(c1, c2):
        assert a.bbox_zyx == b.bbox_zyx and abs(a.score - b.score) < 1e-3


def test_review_file_roundtrip():
    ct = read_volume(os.path.join(DEMO, "ct.nii.gz"))
    lab, cands = C.extract_from_prob(read_mask(os.path.join(DEMO, "prob.nii.gz")), ct.spacing)
    cands[0].status = C.REJECTED
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "r.json")
        C.save_review(p, cands, {"x": 1})
        back, meta = C.load_review(p)
        json.load(open(p))
    assert back == cands and meta == {"x": 1}


def test_box_tables_csv_json_and_mm():
    shape, sp = (100, 120, 130), (0.5, 0.5, 1.0)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "boxes.csv")
        with open(p, "w") as f:
            f.write("name,x_min,y_min,z_min,x_max,y_max,z_max,score\n")
            f.write("a,10,20,30,19,24,33,0.9\nb,50,50,50,59,59,59,0.4\nout,500,500,500,510,510,510,1\n")
        lab, cands, skipped = C.boxes_from_rows(C.read_box_file(p), sp, shape)
        assert [c.name for c in cands] == ["a", "b"] and skipped == 1
        a = cands[0]
        assert a.kind == "box" and a.bbox_zyx == (30, 34, 20, 25, 10, 20) and a.n_vox == 4 * 5 * 10
        assert (lab == a.cid).sum() == a.n_vox
        # same box as JSON, center/size in mm
        p2 = os.path.join(d, "boxes.json")
        json.dump([{"center_x_mm": 7.25, "center_y_mm": 11.0, "center_z_mm": 31.5,
                    "size_x_mm": 5.0, "size_y_mm": 2.5, "size_z_mm": 4.0}], open(p2, "w"))
        _lab, c2, _ = C.boxes_from_rows(C.read_box_file(p2), sp, shape)
        assert c2[0].bbox_zyx == (30, 34, 20, 25, 10, 20), c2[0].bbox_zyx
        # MONAI-style list box
        _lab, c3, _ = C.boxes_from_rows([{"box": [10, 20, 30, 19, 24, 33]}], sp, shape)
        assert c3[0].bbox_zyx == a.bbox_zyx


def test_mask_to_boxes_and_export_voxels():
    ct = read_volume(os.path.join(DEMO, "ct.nii.gz"))
    truth = read_mask(os.path.join(DEMO, "ln_truth.nii.gz"))
    lab, cands = C.extract_from_mask(truth, ct.spacing)
    assert len(cands) == 4
    blab, boxes = C.to_boxes(lab, cands, ct.spacing)
    for m, b in zip(cands, boxes):
        assert b.kind == "box" and b.bbox_zyx == m.bbox_zyx and b.n_vox >= m.n_vox
        sub, _off = C.candidate_mask(blab, b)
        assert sub.all() and sub.size == b.n_vox


def test_iroi_and_npy_candidates():
    shape, sp = (300, 512, 512), (0.7, 0.7, 0.5)
    lab, cands = C.candidates_from_rois(read_iroi(SAMPLE), shape, sp)
    assert sorted(c.name for c in cands) == ["V-1", "otf"]
    assert sorted(c.n_vox for c in cands) == [3218, 5560]
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "m.npy")
        np.save(p, (lab > 0).astype(np.uint8))
        assert read_mask(p, shape).sum() == 3218 + 5560


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
