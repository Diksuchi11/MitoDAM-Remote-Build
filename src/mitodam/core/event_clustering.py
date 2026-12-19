"""Phase D: deterministic event clustering (time + GPS + semantic).

Pure function over dated media items; no DB, no files. Split rules, in
order: (1) time gap > gap_hours; (2) calendar-day change with gap >
midnight_gap_hours; (3) GPS jump > gps_split_meters when both items
have GPS *and* the time gap exceeds 10 minutes (a same-minute GPS
teleport is receiver jitter, not a new event); (4) semantic scene-tag
change (both items tagged, disjoint tag sets) with gap > 15 minutes —
two different events at one venue on one afternoon split, while a
burst of mixed tags seconds apart does not. Items must be pre-sorted
by datetime; input order is preserved within clusters.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta


@dataclass(slots=True)
class ClusterItem:
    file_id: int
    dt: datetime
    gps_lat: float | None = None
    gps_lon: float | None = None
    scene_tags: tuple[str, ...] = ()


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6_371_008.8 * math.asin(math.sqrt(a))


def cluster_event_items(
    items: list[ClusterItem],
    *,
    gap_hours: float = 2.0,
    midnight_gap_hours: float = 1.5,
    gps_split_meters: float = 100.0,
) -> list[list[ClusterItem]]:
    clusters: list[list[ClusterItem]] = []
    current: list[ClusterItem] = []
    last: ClusterItem | None = None
    last_gps: ClusterItem | None = None
    for item in items:
        split = False
        if current and last is not None:
            delta = item.dt - last.dt
            if delta > timedelta(hours=gap_hours):
                split = True
            elif item.dt.date() != last.dt.date() and delta > timedelta(
                    hours=midnight_gap_hours):
                split = True
            elif (last_gps is not None and item.gps_lat is not None
                  and item.gps_lon is not None
                  and delta > timedelta(seconds=90)
                  and _haversine_m(last_gps.gps_lat, last_gps.gps_lon,
                                   item.gps_lat, item.gps_lon)
                  > gps_split_meters):
                split = True
            elif (last.scene_tags and item.scene_tags
                  and not set(last.scene_tags) & set(item.scene_tags)
                  and delta > timedelta(minutes=15)):
                split = True
        if split:
            clusters.append(current)
            current = [item]
            last_gps = item if item.gps_lat is not None else None
        else:
            current.append(item)
            if item.gps_lat is not None:
                last_gps = item
        last = item
    if current:
        clusters.append(current)
    return clusters
