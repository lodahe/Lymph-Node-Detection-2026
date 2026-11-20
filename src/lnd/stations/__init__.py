"""Automatic lymph-node station maps from TotalSegmentator structures.

Rule-based, after Trevor Kuhlengel's LNStationInfo (VNS LNSPlanner) and the IASLC map,
with TotalSegmentator masks in place of the hand-made VNS inputs.

    from lnd.stations import build_station_map
    res = build_station_map("20349_3_11")      # dict: labels (zyx uint8), landmarks, skipped, ...

Axes follow the raw VNS voxel order (arrays zyx):
    +x -> patient left, +y -> posterior, +z -> inferior.
"""
from .pipeline import build_station_map, save_station_map, STATIONS, STATION_IDS, SKIPPED  # noqa: F401
