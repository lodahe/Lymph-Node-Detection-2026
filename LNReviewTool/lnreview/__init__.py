"""LN Review Tool: review lymph-node candidates on CT and export them as VNS .iroi files.

Voxel convention used everywhere in this package
------------------------------------------------
Arrays are numpy (z, y, x) in raw Analyze / VNS voxel order:
    +x -> patient left, +y -> posterior, +z -> inferior.
Spacing is (x, y, z) in mm. A VNS ROI voxel index (x, y, z) is array[z, y, x].
"""
__version__ = "0.1.0"
