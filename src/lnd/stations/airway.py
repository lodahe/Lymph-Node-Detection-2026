"""Airway tree from the TS airway mask: skeleton, carina, main / intermediate / lobar bronchi.

Branches are named by where their distal subtree ends up (which lung lobe), so no airway
labelling tool is needed. Returned paths are lists of (z, y, x) in the caller's array grid.
"""
from collections import deque

import numpy as np
from scipy import ndimage as ndi

try:
    from skimage.morphology import skeletonize_3d as _skel3d   # skimage < 0.23
except ImportError:  # pragma: no cover
    _skel3d = None
from skimage.morphology import skeletonize

LOBES = ["RUL", "RML", "RLL", "LUL", "LLL"]           # vote index 1..5
RIGHT, LEFT = (1, 2, 3), (4, 5)
# Fallback lengths (mm) along the main skeleton path when the lobar split cannot be found from the lobe votes
# (e.g. incomplete TS airway / lobe masks). Typical adult lengths: RMB ~20, BI ~25, LMB ~45 mm.
FALLBACK_MM = {"RMB": 20.0, "BI": 25.0, "LMB": 45.0}
_N26 = [(dz, dy, dx) for dz in (-1, 0, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dz, dy, dx) != (0, 0, 0)]


def _skeleton(mask):
    if _skel3d is not None:
        return _skel3d(mask) > 0
    return skeletonize(mask) > 0


def _largest_cc(m, conn=3):
    lab, n = ndi.label(m, structure=ndi.generate_binary_structure(3, conn))
    if n == 0:
        return m
    s = np.bincount(lab.ravel()); s[0] = 0
    return lab == s.argmax()


class AirwayTree(object):
    def __init__(self, airway, lobe_label, spz):
        """airway: bool zyx; lobe_label: uint8 zyx (0 none, 1..5 = LOBES); spz: spacing (z,y,x) mm"""
        self.spz = np.asarray(spz, float)
        aw = _largest_cc(airway)
        idx = np.nonzero(aw)
        self.off = np.array([i.min() for i in idx])
        hi = np.array([i.max() + 1 for i in idx])
        sub = aw[self.off[0]:hi[0], self.off[1]:hi[1], self.off[2]:hi[2]]
        sk = _largest_cc(_skeleton(sub))
        pts = np.argwhere(sk)
        self.pts = pts + self.off                       # skeleton voxels in caller grid
        lob = lobe_label[tuple(self.pts.T)]
        index = -np.ones(sk.shape, np.int64)
        index[tuple(pts.T)] = np.arange(len(pts))
        root = int(np.argmin(pts[:, 0]))                  # top of the trachea
        parent = -np.ones(len(pts), np.int64)
        order = [root]
        seen = np.zeros(len(pts), bool); seen[root] = True
        q = deque([root])
        sh = np.array(sk.shape)
        while q:
            i = q.popleft()
            p = pts[i]
            for d in _N26:
                c = p + d
                if (c < 0).any() or (c >= sh).any():
                    continue
                j = index[c[0], c[1], c[2]]
                if j >= 0 and not seen[j]:
                    seen[j] = True; parent[j] = i; order.append(j); q.append(j)
        self.parent = parent
        self.root = root
        n = len(pts)
        self.children = [[] for _ in range(n)]
        for j in order[1:]:
            self.children[parent[j]].append(j)
        votes = np.zeros((n, 6), np.int64)
        votes[np.arange(n), lob] = 1
        size = np.ones(n, np.int64)
        for j in reversed(order[1:]):
            votes[parent[j]] += votes[j]
            size[parent[j]] += size[j]
        self.votes, self.size = votes, size
        # a child counts as a real branch if its subtree reaches into the lungs
        self.min_votes = max(20, int(0.002 * votes[root, 1:].sum()))

    # ---- helpers -------------------------------------------------------------
    def big_children(self, i):
        return [c for c in self.children[i] if self.votes[c, 1:].sum() >= self.min_votes]

    def frac(self, i, lobes):
        v = self.votes[i, 1:].astype(float)
        return v[[l - 1 for l in lobes]].sum() / max(1.0, v.sum())

    def path(self, a, b):
        """skeleton indices from a down to b (b must be a descendant of a)"""
        out = [b]
        while out[-1] != a and out[-1] >= 0:
            out.append(int(self.parent[out[-1]]))
        return out[::-1]

    def walk_until_split(self, start, test, max_steps=100000):
        """Go down from `start` along the biggest child until a node whose big children pass test(children)."""
        i = start
        for _ in range(max_steps):
            ch = self.big_children(i)
            if not ch:
                return i, []
            if len(ch) >= 2:
                good = test(ch)
                if good is not None:
                    return i, good
            i = max(ch, key=lambda c: self.votes[c, 1:].sum())
        return i, []

    def walk_mm(self, start, length_mm):
        """Follow the biggest child for `length_mm` along the skeleton."""
        i, acc, out = start, 0.0, [start]
        while acc < length_mm:
            ch = self.big_children(i) or self.children[i]
            if not ch:
                break
            j = max(ch, key=lambda c: self.size[c])
            acc += float(np.linalg.norm((self.pts[j] - self.pts[i]) * self.spz))
            out.append(j); i = j
        return out

    def xyz(self, ids):
        return self.pts[np.asarray(ids, int)]

    # ---- labelling -----------------------------------------------------------
    def label(self):
        """Find carina, RMB, bronchus intermedius, LMB and the five lobar bronchi."""
        def lr_split(ch):
            r = [c for c in ch if self.frac(c, RIGHT) > 0.8]
            l = [c for c in ch if self.frac(c, LEFT) > 0.8]
            if r and l:
                return (max(r, key=lambda c: self.votes[c, 1:].sum()), max(l, key=lambda c: self.votes[c, 1:].sum()))
            return None

        def split(a, b):
            def t(ch):
                ca = [c for c in ch if self.frac(c, a) > 0.7]
                cb = [c for c in ch if self.frac(c, b) > 0.7]
                if ca and cb:
                    return (max(ca, key=lambda c: self.votes[c, 1:].sum()), max(cb, key=lambda c: self.votes[c, 1:].sum()))
                return None
            return t

        res = {}
        carina, rl = self.walk_until_split(self.root, lr_split)
        if not rl:
            raise RuntimeError("carina not found")
        r0, l0 = rl
        res["carina"] = carina
        res["trachea_path"] = self.path(self.root, carina)
        fallback = []
        rul_node, ch = self.walk_until_split(r0, split((1,), (2, 3)))
        if ch:
            res["RMB"] = self.path(carina, rul_node)
            res["RUL"] = self.walk_mm(ch[0], 15)
            rml_node, ch2 = self.walk_until_split(ch[1], split((2,), (3,)))
            if ch2:
                res["BI"] = self.path(rul_node, rml_node)
                res["RML"] = self.walk_mm(ch2[0], 15)
                res["RLL"] = self.walk_mm(ch2[1], 15)
            else:   # lobe votes do not separate RML / RLL: follow the main path for a typical BI length
                res["BI"] = self.walk_mm(ch[1], FALLBACK_MM["BI"])
                fallback.append("BI")
        else:       # no RUL split found: follow the right main branch for a typical RMB length
            res["RMB"] = self.path(carina, r0) + self.walk_mm(r0, FALLBACK_MM["RMB"])[1:]
            fallback.append("RMB")
        lb_node, ch = self.walk_until_split(l0, split((4,), (5,)))
        if ch:
            res["LMB"] = self.path(carina, lb_node)
            res["LUL"] = self.walk_mm(ch[0], 15)
            res["LLL"] = self.walk_mm(ch[1], 15)
        else:       # no LUL / LLL split found: follow the left main branch for a typical LMB length
            res["LMB"] = self.path(carina, l0) + self.walk_mm(l0, FALLBACK_MM["LMB"])[1:]
            fallback.append("LMB")
        res["fallback"] = tuple(fallback)   # tuple, so callers that collect list-valued paths skip it
        return res
