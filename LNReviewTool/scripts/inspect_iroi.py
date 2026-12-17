"""Print the contents of VNS ROI files (.iroi or .roi).

    python scripts/inspect_iroi.py samples/LNSPlanner_sample_ROIs.iroi [more files ...]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lnreview.io.iroi import read_iroi, read_roi_y2005  # noqa: E402


def show(r, label):
    mn, mx = r.bounds()
    print("  %-14s name=%-10r voxels=%-7d min(x,y,z)=%s max=%s color=%s opacity=%.2f flags=%d desc=%r"
          % (label, r.name, len(r.voxels), mn, mx, r.color, r.opacity, r.flags, r.description))


def main(paths):
    for p in paths:
        print(p)
        if p.lower().endswith(".iroi"):
            for i, r in enumerate(read_iroi(p)):
                show(r, "ROI %d" % (i + 1))
        else:
            tree, ext, rois = read_roi_y2005(p)
            show(tree, "TREE")
            show(ext, "EXTTREE")
            for i, r in enumerate(rois):
                show(r, "ROI %d" % (i + 1))


if __name__ == "__main__":
    main(sys.argv[1:] or [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                       "samples", "LNSPlanner_sample_ROIs.iroi")])
