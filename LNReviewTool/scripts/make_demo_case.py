"""Make a small synthetic chest phantom to try the tool without real data.

    python scripts/make_demo_case.py            # -> demo/
    python run_app.py --ct demo/ct.nii.gz --ts-dir demo/totalseg --pred demo/prob.nii.gz --pred-kind prob

Same conventions as the real data: (z, y, x) arrays, +x patient left, +y posterior, +z inferior,
origin 0, identity direction. Also writes demo/ct.hdr/.img (Analyze) to test that reader.
"""
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lnreview.io.volume import write_like  # noqa: E402

import SimpleITK as sitk  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "demo")
SHAPE = (180, 256, 256)            # z, y, x
SP = (0.75, 0.75, 1.0)             # x, y, z mm


def tube(shape, p0, p1, r):
    """Boolean cylinder between two (z, y, x) points, radius r voxels."""
    z, y, x = np.ogrid[:shape[0], :shape[1], :shape[2]]
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    L2 = (d ** 2).sum()
    t = ((z - p0[0]) * d[0] + (y - p0[1]) * d[1] + (x - p0[2]) * d[2]) / L2
    t = np.clip(t, 0, 1)
    dist2 = (z - p0[0] - t * d[0]) ** 2 + (y - p0[1] - t * d[1]) ** 2 + (x - p0[2] - t * d[2]) ** 2
    return dist2 <= r * r


def ball(shape, c, r):
    z, y, x = np.ogrid[:shape[0], :shape[1], :shape[2]]
    return ((z - c[0]) / r[0]) ** 2 + ((y - c[1]) / r[1]) ** 2 + ((x - c[2]) / r[2]) ** 2 <= 1


def write_analyze(arr, sp, base):
    """Minimal Analyze 7.5 writer (int16), raw voxel order like VNS."""
    nz, ny, nx = arr.shape
    h = bytearray(348)
    struct.pack_into("<i", h, 0, 348)
    struct.pack_into("<8h", h, 40, 3, nx, ny, nz, 1, 0, 0, 0)
    struct.pack_into("<h", h, 70, 4)        # int16
    struct.pack_into("<h", h, 72, 16)
    struct.pack_into("<8f", h, 76, 0, sp[0], sp[1], sp[2], 0, 0, 0, 0)
    with open(base + ".hdr", "wb") as f:
        f.write(h)
    arr.astype("<i2").tofile(base + ".img")


def main():
    rng = np.random.default_rng(0)
    os.makedirs(os.path.join(OUT, "totalseg"), exist_ok=True)
    sh = SHAPE
    ct = np.full(sh, -1000, np.float32)
    body = ball(sh, (90, 128, 128), (140, 100, 120))
    ct[body] = 40
    lung_r = ball(sh, (95, 125, 80), (75, 60, 42))      # patient right = low x
    lung_l = ball(sh, (95, 125, 176), (75, 60, 42))
    cavity = lung_r | lung_l | ball(sh, (95, 120, 128), (75, 55, 40))
    ct[lung_r | lung_l] = -850
    medi = ball(sh, (95, 115, 128), (70, 40, 26)) & ~(lung_r | lung_l)
    ct[medi] = 35
    # airway: trachea + two main bronchi + a few branches
    trachea = tube(sh, (0, 112, 128), (70, 112, 128), 7)
    br_r = tube(sh, (70, 112, 128), (100, 118, 92), 5)
    br_l = tube(sh, (70, 112, 128), (105, 118, 166), 5)
    sub = [tube(sh, (100, 118, 92), (140, 130, 78), 3), tube(sh, (100, 118, 92), (115, 100, 70), 3),
           tube(sh, (105, 118, 166), (145, 132, 180), 3), tube(sh, (105, 118, 166), (118, 98, 186), 3)]
    airway_lung = br_r | br_l
    for s in sub:
        airway_lung |= s
    ct[trachea | airway_lung] = -1000
    # lymph nodes (true) next to the airway
    nodes = [((72, 125, 112), (5, 4, 4)), ((80, 120, 146), (6, 5, 5)), ((50, 125, 118), (4, 4, 4)),
             ((95, 128, 104), (5, 4, 4))]
    ln = np.zeros(sh, bool)
    for c, r in nodes:
        ln |= ball(sh, c, r)
    ct[ln] = 45
    ct += rng.normal(0, 15, sh).astype(np.float32)
    ct = ct.astype(np.int16)

    # model output: true nodes with high prob + some false positives
    prob = np.zeros(sh, np.float32)
    for c, r in nodes:
        prob[ball(sh, c, (r[0] + 1, r[1] + 1, r[2] + 1))] = rng.uniform(0.7, 0.95)
    for _ in range(12):
        c = (rng.integers(40, 150), rng.integers(90, 150), rng.integers(100, 156))
        r = tuple(int(v) for v in rng.integers(2, 5, 3))
        prob[ball(sh, c, r) & medi] = max(prob.max() * 0, rng.uniform(0.15, 0.8))

    write_like(ct, SP, os.path.join(OUT, "ct.nii.gz"), sitk.sitkInt16)
    write_analyze(ct, SP, os.path.join(OUT, "ct"))
    write_like(prob, SP, os.path.join(OUT, "prob.nii.gz"), sitk.sitkFloat32)
    write_like(ln.astype(np.uint8), SP, os.path.join(OUT, "ln_truth.nii.gz"), sitk.sitkUInt8)
    ts = {"thoracic_cavity": cavity & ~medi, "mediastinum": medi, "trachea": trachea,
          "lung_airways": airway_lung, "aorta": tube(sh, (20, 105, 140), (110, 140, 140), 6) & medi}
    for k, v in ts.items():
        write_like(v.astype(np.uint8), SP, os.path.join(OUT, "totalseg", k + ".nii.gz"), sitk.sitkUInt8)
    print("demo case written to", OUT)


if __name__ == "__main__":
    main()
