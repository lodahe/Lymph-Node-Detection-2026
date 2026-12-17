"""Start the LN Review Tool.

    conda activate lndreview
    python run_app.py                                    # empty window, use the File menu
    python run_app.py --case 21405_106                   # a case from data/raw/mipl_hr (+ its TS masks)
    python run_app.py --case 21405_106 --pred experiments/.../predictions/21405_106_prob.nii.gz
    python run_app.py --ct D:/cases/xyz/xyz.hdr --ts-dir D:/cases/xyz/totalseg --pred D:/cases/xyz/prob.nii.gz
    python run_app.py --session D:/cases/xyz/xyz_review.json

--pred-kind: prob | prob1000 | mask | labels (asked in a dialog when omitted).
--cand-as: mask | box. Box tables (.csv/.json) always give box candidates.
Predictions on the cropped training grid are put back on the CT grid with crop.json
(found automatically in data/processed/ts_cavity_crop/<case>/, or give --crop-json).
"""
import argparse
import os
import sys

os.environ.setdefault("QT_API", "pyside6")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from qtpy import QtCore, QtWidgets  # noqa: E402

from lnreview.config import load_config  # noqa: E402
from lnreview.gui.main_window import MainWindow  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description="LN Review Tool")
    ap.add_argument("--config", help="settings file (default: configs/default.json)")
    ap.add_argument("--case", help="case id in data/raw/mipl_hr")
    ap.add_argument("--ct", help="CT file (.nii.gz or Analyze .hdr)")
    ap.add_argument("--ts-dir", help="TotalSegmentator output folder of this CT")
    ap.add_argument("--airway", help="airway mask (.nii.gz) or VNS .roi file")
    ap.add_argument("--iroi", nargs="*", default=[], help="VNS .iroi/.roi files to show as layers")
    ap.add_argument("--pred", help="candidates: LN mask / label map / probability map, box table (.csv/.json) or .iroi")
    ap.add_argument("--pred-kind", choices=["prob", "prob1000", "mask", "labels"],
                    help="how to read a volume (asked in a dialog when omitted)")
    ap.add_argument("--cand-as", choices=["mask", "box"], help="show/export candidates as masks or bounding boxes")
    ap.add_argument("--crop-json", help="crop.json for a prediction on the cropped grid")
    ap.add_argument("--session", help="review session .json to reopen")
    a = ap.parse_args(argv)

    QtCore.QCoreApplication.setAttribute(QtCore.Qt.AA_ShareOpenGLContexts)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    app.setApplicationName("LN Review Tool")
    w = MainWindow(load_config(a.config))
    w.show()
    app.processEvents()

    def run(fn, *args, **kw):
        w._guard(lambda: fn(*args, **kw))

    if a.session:
        run(w.open_session, a.session)
    elif a.case or a.ct:
        if a.case:
            run(w.open_project_case, a.case, load_pred=False)
        else:
            run(w.open_ct, a.ct)
        if w.case is not None:
            if a.ts_dir:
                run(w.load_ts_dir, a.ts_dir)
            if a.airway:
                run(w.load_airway, a.airway)
            for p in a.iroi:
                run(w.import_roi_file, p)
            if a.pred:
                if a.pred.lower().endswith((".csv", ".tsv", ".txt", ".json", ".iroi")):
                    run(w.load_candidates, a.pred, a.cand_as)
                else:
                    run(w.load_model_output, a.pred, a.pred_kind, a.crop_json, a.cand_as or
                        (None if a.pred_kind is None else "mask"))
    return app.exec_() if hasattr(app, "exec_") else app.exec()


if __name__ == "__main__":
    sys.exit(main())
