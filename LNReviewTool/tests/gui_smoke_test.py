"""End-to-end check on the demo phantom: load, review, save/reopen a session, export .iroi.

    python scripts/make_demo_case.py
    python tests/gui_smoke_test.py            # writes tests/_out/ (screenshot, session, .iroi)
"""
import os
import sys

os.environ.setdefault("QT_API", "pyside6")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
from qtpy import QtWidgets  # noqa: E402

from lnreview.config import load_config  # noqa: E402
from lnreview.core import candidates as C  # noqa: E402
from lnreview.gui.main_window import MainWindow  # noqa: E402
from lnreview.io.iroi import read_iroi, roi_to_mask  # noqa: E402

DEMO = os.path.join(ROOT, "demo")
OUT = os.path.join(ROOT, "tests", "_out")


def main():
    os.makedirs(OUT, exist_ok=True)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    w = MainWindow(load_config())
    w.resize(1600, 1000)
    w.show()
    app.processEvents()
    w.open_ct(os.path.join(DEMO, "ct.nii.gz"))
    w.load_ts_dir(os.path.join(DEMO, "totalseg"))
    w.case.layers["mediastinum"].visible = True
    w.layer_panel.rebuild()
    w.load_model_output(os.path.join(DEMO, "prob.nii.gz"), kind="prob")
    n = len(w.case.cands)
    assert n > 0, "no candidates"
    print("candidates:", n)

    # review: accept the first two, reject the next three, undo one
    ids = [c.cid for c in w.case.cands]
    w.set_status(ids[:2], C.ACCEPTED)
    w.set_status(ids[2:5], C.REJECTED)
    w.undo()
    assert w.case.cand_by_id(ids[2]).status == C.PENDING
    w.set_status([ids[2]], C.REJECTED)
    w.select_candidate(ids[0])
    app.processEvents()
    w.grab().save(os.path.join(OUT, "main_window.png"))
    if w.view3d.enabled:
        w.view3d.plotter.screenshot(os.path.join(OUT, "view3d.png"))

    # session round trip
    sess = os.path.join(OUT, "demo_review.json")
    w.save_session_path = sess
    w.session_path = sess
    w.save_session()
    statuses = {c.cid: c.status for c in w.case.cands}
    w.dirty = False
    w.open_session(sess)
    assert {c.cid: c.status for c in w.case.cands} == statuses, "session statuses differ"

    # export and check the voxels of every exported ROI
    out = w.export_iroi(os.path.join(OUT, "demo_LN_ROIs.iroi"), statuses=[C.PENDING, C.ACCEPTED])
    rois = read_iroi(out)
    keep = [c for c in w.case.cands if c.status != C.REJECTED]
    assert len(rois) == len(keep), (len(rois), len(keep))
    union = np.zeros(w.case.shape, bool)
    for r in rois:
        union |= roi_to_mask(r, w.case.shape)
    expect = np.isin(w.case.cand_labels, [c.cid for c in keep])
    assert (union == expect).all(), "exported voxels differ from the candidates"
    print("exported %d ROIs, voxels match" % len(rois))

    # LN mask as bounding-box candidates
    w.dirty = False
    w.load_model_output(os.path.join(DEMO, "ln_truth.nii.gz"), kind="mask", representation="box")
    assert len(w.case.cands) == 4 and all(c.kind == "box" for c in w.case.cands)
    w.set_status([w.case.cands[0].cid], C.REJECTED)
    w.select_candidate(w.case.cands[1].cid)
    app.processEvents()
    w.grab().save(os.path.join(OUT, "boxes.png"))
    out = w.export_iroi(os.path.join(OUT, "demo_boxes.iroi"), statuses=[C.PENDING, C.ACCEPTED])
    rois = read_iroi(out)
    assert sorted(len(r.voxels) for r in rois) == sorted(c.n_vox for c in w.case.cands[1:])
    # the export summary is itself a box table: load it back as candidates
    w.dirty = False
    w.load_candidates(os.path.splitext(out)[0] + "_summary.csv")
    assert len(w.case.cands) == 3 and all(c.kind == "box" for c in w.case.cands)
    # .iroi back as mask candidates
    w.load_candidates(os.path.join(OUT, "demo_LN_ROIs.iroi"), representation="mask")
    assert len(w.case.cands) == len(keep)
    print("box / table / iroi candidate loading OK")
    w.dirty = False
    w.close()
    print("OK")


if __name__ == "__main__":
    main()
