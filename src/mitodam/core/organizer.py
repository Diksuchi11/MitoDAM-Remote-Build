"""Module 4: Temporal & GPS Event Clustering + Pluggable Event Namer (Offline + Gemini Hook)."""

from __future__ import annotations

import json
import math
import os
import sqlite3
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Protocol

from mitodam.config import AppSettings, FileCategory
from mitodam.db.connection import DatabaseManager
from mitodam.db.repositories import ScanRunRepository
from mitodam.platform.win32_paths import join_rel_path, sanitize_rel_path, sanitize_windows_filename

_MONTH_NAMES = (
    "", "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)

# Generic folder names ignored when mining event hints from source paths
_GENERIC_FOLDER_NAMES = frozenset({
    "", ".", "dcim", "100apple", "101apple", "102apple", "100andro", "100canon",
    "100nikon", "100msdcf", "camera", "camera roll", "saved pictures", "pictures",
    "photos", "videos", "movies", "media", "downloads", "download", "desktop",
    "documents", "new folder", "untitled", "whatsapp images", "whatsapp video",
    "screenshots", "iphone", "android", "backup", "backups", "misc", "other",
    "export", "exports", "import", "imports", "temp", "tmp",
})

# Built-in seed gazetteer (major global metro anchors; full GeoNames cities5000 can be imported)
_SEED_CITIES: tuple[tuple[str, str, str, float, float], ...] = (
    ("Seattle", "WA", "US", 47.6062, -122.3321),
    ("San Francisco", "CA", "US", 37.7749, -122.4194),
    ("Los Angeles", "CA", "US", 34.0522, -118.2437),
    ("New York", "NY", "US", 40.7128, -74.0060),
    ("Chicago", "IL", "US", 41.8781, -87.6298),
    ("Austin", "TX", "US", 30.2672, -97.7431),
    ("Miami", "FL", "US", 25.7617, -80.1918),
    ("Denver", "CO", "US", 39.7392, -104.9903),
    ("Boston", "MA", "US", 42.3601, -71.0589),
    ("Honolulu", "HI", "US", 21.3069, -157.8583),
    ("Vancouver", "BC", "CA", 49.2827, -123.1207),
    ("Toronto", "ON", "CA", 43.6532, -79.3832),
    ("London", "ENG", "GB", 51.5072, -0.1276),
    ("Paris", "IDF", "FR", 48.8566, 2.3522),
    ("Berlin", "BE", "DE", 52.5200, 13.4050),
    ("Munich", "BY", "DE", 48.1351, 11.5820),
    ("Amsterdam", "NH", "NL", 52.3676, 4.9041),
    ("Rome", "LAZ", "IT", 41.9028, 12.4964),
    ("Barcelona", "CT", "ES", 41.3874, 2.1686),
    ("Zurich", "ZH", "CH", 47.3769, 8.5417),
    ("Tokyo", "TYO", "JP", 35.6762, 139.6503),
    ("Kyoto", "KYO", "JP", 35.0116, 135.7681),
    ("Osaka", "OSA", "JP", 34.6937, 135.5023),
    ("Seoul", "SEL", "KR", 37.5665, 126.9780),
    ("Singapore", "SG", "SG", 1.3521, 103.8198),
    ("Sydney", "NSW", "AU", -33.8688, 151.2093),
    ("Melbourne", "VIC", "AU", -37.8136, 144.9631),
    ("Bengaluru", "KA", "IN", 12.9716, 77.5946),
    ("Mumbai", "MH", "IN", 19.0760, 72.8777),
    ("New Delhi", "DL", "IN", 28.6139, 77.2090),
    ("Hyderabad", "TG", "IN", 17.3850, 78.4867),
    ("Chennai", "TN", "IN", 13.0827, 80.2707),
    ("Kolkata", "WB", "IN", 22.5726, 88.3639),
    ("Pune", "MH", "IN", 18.5204, 73.8567),
    ("Ahmedabad", "GJ", "IN", 23.0225, 72.5714),
    ("Jaipur", "RJ", "IN", 26.9124, 75.7873),
    ("Udaipur", "RJ", "IN", 24.5854, 73.7125),
    ("Goa", "GA", "IN", 15.4909, 73.8278),
    ("Kochi", "KL", "IN", 9.9312, 76.2673),
    ("Mysuru", "KA", "IN", 12.2958, 76.6394),
    ("Varanasi", "UP", "IN", 25.3176, 82.9739),
    ("Chandigarh", "CH", "IN", 30.7333, 76.7794),
    ("Bali", "BA", "ID", -8.4095, 115.1889),
    ("Bangkok", "BKK", "TH", 13.7563, 100.5018),
    ("Dubai", "DU", "AE", 25.2048, 55.2708),
    ("Reykjavik", "IS", "IS", 64.1466, -21.9426),
    ("Banff", "AB", "CA", 51.1784, -115.5708),
    ("Yosemite", "CA", "US", 37.8651, -119.5383),
)


def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in meters between two WGS84 coordinates."""
    r_meters = 6_371_008.8
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    return 2.0 * r_meters * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometers between two WGS84 coordinates."""
    return haversine_meters(lat1, lon1, lat2, lon2) / 1000.0


class OfflineGazetteer:
    """100% offline SQLite reverse-geocoder (fast bounding-box lookup)."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        if db_path is None:
            # Resolve relative to repo/bundle assets/geo/gazetteer.sqlite
            # (frozen-aware: _MEIPASS/assets in the PyInstaller bundle).
            from mitodam.asset_paths import resolve_asset

            db_path = resolve_asset("geo", "gazetteer.sqlite")
        self.db_path = Path(db_path)
        self._ensure_initialized()

    def _ensure_initialized(self) -> None:
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self.db_path))
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS cities (
                        city_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        name    TEXT NOT NULL,
                        region  TEXT NOT NULL,
                        country TEXT NOT NULL,
                        lat     REAL NOT NULL,
                        lon     REAL NOT NULL
                    )
                    """
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_cities_lat_lon ON cities(lat, lon)")
                cnt = conn.execute("SELECT COUNT(*) FROM cities").fetchone()[0]
                if cnt == 0:
                    conn.executemany(
                        "INSERT INTO cities (name, region, country, lat, lon) VALUES (?, ?, ?, ?, ?)",
                        _SEED_CITIES,
                    )
                conn.commit()
            finally:
                conn.close()
        except OSError:
            # Read-only bundle fallback: keep in-memory lookups via _SEED_CITIES
            pass

    def reverse_geocode(self, lat: float, lon: float, max_distance_km: float = 80.0) -> str | None:
        """Resolve (lat, lon) to nearest 'City_Region' offline within max_distance_km."""
        delta_deg = max_distance_km / 111.0 + 0.5
        candidates: list[tuple[str, str, str, float, float]] = []

        if self.db_path.exists():
            try:
                conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
                try:
                    rows = conn.execute(
                        """
                        SELECT name, region, country, lat, lon FROM cities
                        WHERE lat BETWEEN ? AND ? AND lon BETWEEN ? AND ?
                        """,
                        (lat - delta_deg, lat + delta_deg, lon - delta_deg * 2, lon + delta_deg * 2),
                    ).fetchall()
                    candidates = [(str(r[0]), str(r[1]), str(r[2]), float(r[3]), float(r[4])) for r in rows]
                finally:
                    conn.close()
            except sqlite3.Error:
                candidates = list(_SEED_CITIES)
        else:
            candidates = list(_SEED_CITIES)

        best_label: str | None = None
        best_dist = max_distance_km
        for name, region, country, clat, clon in candidates:
            dist = haversine_km(lat, lon, clat, clon)
            if dist <= best_dist:
                best_dist = dist
                suffix = region if country == "US" else country
                best_label = sanitize_windows_filename(f"{name}_{suffix}", max_len=48)
        return best_label


@dataclass(slots=True)
class ClusterSummary:
    start_dt: datetime
    end_dt: datetime
    file_count: int
    photo_count: int
    video_count: int
    centroid_lat: float | None
    centroid_lon: float | None
    location_label: str | None
    folder_hints: tuple[str, ...]
    camera_models: tuple[str, ...]
    burst_density_per_min: float = 0.0
    scene_tags: tuple[str, ...] = ()
    people_names: tuple[str, ...] = ()


_WEDDING_RITUAL_TAGS: frozenset[str] = frozenset({
    "Haldi_Ceremony",
    "Mehndi_Ceremony",
    "Sangeet_Night",
    "Wedding_Muhurtham",
    "Wedding_Reception",
    "Wedding_Celebration",
})


def load_events_taxonomy() -> dict:
    """Load the shipped event taxonomy (``src/mitodam/data/events_taxonomy.json``).

    Universal + Indian cultural event vocabulary (weddings, Haldi, Sangeet,
    Mehndi, Reception, Diwali, Sankranti/Pongal, Holi, Ugadi, Temple/Pilgrimage,
    Birthdays, Graduations, Death Anniversary [respectful_private], Trips).
    """
    path = Path(__file__).resolve().parent.parent / "data" / "events_taxonomy.json"
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict) or not isinstance(data.get("events"), list):
        raise ValueError(f"events_taxonomy.json is malformed: {path}")
    return data


def match_taxonomy_event_tags(*texts: str) -> list[str]:
    """Match folder/filename/context strings against events_taxonomy.json keywords (data-driven)."""
    haystack = " ".join(t for t in texts if t).lower().replace("_", " ").replace("-", " ")
    if not haystack.strip():
        return []
    try:
        taxonomy = load_events_taxonomy()
    except Exception:
        return []
    specific: list[str] = []
    seen: set[str] = set()
    generic_names = {"Festival", "Religious_Festival", "Travel", "Trip", "Celebration", "Family_Gathering", "Nature_Outing", "Food_Celebration"}
    for ev in taxonomy.get("events", []):
        if str(ev.get("handling") or "") == "document_private":
            continue
        folder_name = str(ev.get("folder_name") or "").strip()
        if not folder_name or folder_name in seen or folder_name in generic_names:
            continue
        for kw in ev.get("keywords", []):
            k = str(kw).strip().lower()
            if k and k in haystack:
                specific.append(folder_name)
                seen.add(folder_name)
                break
    return specific


class EventNamerProtocol(Protocol):
    """Pluggable interface for naming temporal/GPS event folders."""

    def name_event(self, summary: ClusterSummary) -> tuple[str, str]:
        """Return (sanitized_event_title, namer_source_tag)."""
        ...


class OfflineRuleEventNamer:
    """Default 100% offline culturally aware, People-aware & reverse-geocoding Event Namer."""

    def __init__(self, gazetteer: OfflineGazetteer | None = None) -> None:
        self._gazetteer = gazetteer or OfflineGazetteer()

    def name_event(self, summary: ClusterSummary) -> tuple[str, str]:
        # 1. Offline GPS reverse-geocoding
        loc = summary.location_label
        if loc is None and summary.centroid_lat is not None and summary.centroid_lon is not None:
            loc = self._gazetteer.reverse_geocode(summary.centroid_lat, summary.centroid_lon)

        # 2. Culturally aware ceremonial / milestone classification (Haldi, Sangeet, Muhurtham, Birthday, Festival)
        primary_scene = summary.scene_tags[0] if summary.scene_tags else None
        if primary_scene:
            if loc and primary_scene.lower() not in loc.lower():
                return sanitize_windows_filename(f"{loc}_{primary_scene}", max_len=56), "CULTURAL_SCENE"
            return sanitize_windows_filename(primary_scene, max_len=56), "CULTURAL_SCENE"

        # 3. Meaningful source folder hint (non-generic)
        hint = summary.folder_hints[0] if summary.folder_hints else None

        if loc and hint and hint.lower() not in loc.lower():
            return sanitize_windows_filename(f"{loc}_{hint}", max_len=56), "OFFLINE_GEO"
        if loc:
            return sanitize_windows_filename(loc, max_len=56), "OFFLINE_GEO"
        if hint:
            return sanitize_windows_filename(hint, max_len=56), "FOLDER_HINT"

        # 4. Persistent People milestone fallback when named family members appear
        if summary.people_names:
            lead_person = sanitize_windows_filename(summary.people_names[0], max_len=28)
            return sanitize_windows_filename(f"{lead_person}_Moments", max_len=56), "PEOPLE_INDEX"

        # 5. Clean descriptive fallback (incorporating burst density)
        if summary.video_count > 0 and summary.photo_count == 0:
            kind = "Video_Clips"
        elif summary.burst_density_per_min >= 3.0 and summary.file_count >= 8:
            kind = "Event_Burst_Session"
        elif summary.photo_count >= 15:
            kind = "Photo_Session"
        else:
            kind = "Media_Moment"
        return kind, "RULE"


class GeminiEventNamer:
    """Optional opt-in Gemini API Event Namer (privacy-minimized metadata only).

    Falls back transparently to OfflineRuleEventNamer if disabled, offline, or on error.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        fallback: EventNamerProtocol | None = None,
        timeout_seconds: float = 8.0,
    ) -> None:
        self._api_key = api_key.strip()
        self._model = model
        self._fallback = fallback or OfflineRuleEventNamer()
        self._timeout = timeout_seconds

    def name_event(self, summary: ClusterSummary) -> tuple[str, str]:
        if not self._api_key:
            return self._fallback.name_event(summary)

        prompt = (
            "Generate a concise 2-to-4 word filesystem-safe folder event title "
            "(Title_Case_With_Underscores, ASCII letters/digits only, no date prefix) "
            "for a photo/video event with metadata: "
            f"date={summary.start_dt.strftime('%Y-%m-%d')}, "
            f"location={summary.location_label or 'Unknown'}, "
            f"folder_hints={list(summary.folder_hints[:3])}, "
            f"photos={summary.photo_count}, videos={summary.video_count}. "
            "Reply ONLY with the folder title."
        )
        model_clean = "".join(ch for ch in self._model if ch.isalnum() or ch in "._-") or "gemini-2.5-flash"
        # Build 4 security fix: the API key is sent as the x-goog-api-key
        # header, never as a URL query parameter — keys in URLs can land
        # in server/proxy logs. (Previously the key was appended to the
        # request URL as a query parameter.)
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_clean}:generateContent"
        )
        if not url.startswith("https://generativelanguage.googleapis.com/"):
            return self._fallback.name_event(summary)
        body = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self._api_key,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
            clean = sanitize_windows_filename(text.splitlines()[0], max_len=56)
            if clean and clean != "Untitled":
                return clean, "GEMINI"
        except (urllib.error.URLError, KeyError, IndexError, ValueError, TimeoutError):
            pass
        return self._fallback.name_event(summary)


@dataclass(slots=True)
class OrganizerSummary:
    run_id: int
    clusters_created: int
    media_assigned: int
    elapsed_seconds: float


def _extract_meaningful_folder_hint(parent_rel_dir: str) -> str | None:
    if not parent_rel_dir:
        return None
    parts = [p.strip() for p in parent_rel_dir.replace("/", "\\").split("\\") if p.strip()]
    for part in reversed(parts):
        low = part.lower()
        if low in _GENERIC_FOLDER_NAMES:
            continue
        # Skip pure numeric year/month folders like '2024' or '07'
        if part.isdigit():
            continue
        return sanitize_windows_filename(part, max_len=40)
    return None


def build_event_rel_dir(start_dt: datetime, event_title: str) -> str:
    """Build sanitized `<Year>\\<MM_MonthName>\\<YYYY-MM-DD_EventName>` (traversal-proof)."""
    year = f"{start_dt.year:04d}"
    month_dir = f"{start_dt.month:02d}_{_MONTH_NAMES[start_dt.month]}"
    date_prefix = start_dt.strftime("%Y-%m-%d")
    slug = sanitize_windows_filename(event_title, max_len=56)
    return sanitize_rel_path(f"{year}\\{month_dir}\\{date_prefix}_{slug}")


class EventOrganizer:
    """Clusters kept media by temporal gaps + GPS proximity and assigns target hierarchy."""

    def __init__(
        self,
        db: DatabaseManager,
        settings: AppSettings | None = None,
        gazetteer: OfflineGazetteer | None = None,
        event_namer: EventNamerProtocol | None = None,
    ) -> None:
        self._db = db
        self._settings = settings or AppSettings()
        self._runs = ScanRunRepository(db)
        self._gazetteer = gazetteer or OfflineGazetteer()
        if event_namer is not None:
            self._namer = event_namer
        elif self._settings.gemini_api_key.strip():
            self._namer = GeminiEventNamer(
                api_key=self._settings.gemini_api_key,
                model=self._settings.gemini_model,
                fallback=OfflineRuleEventNamer(self._gazetteer),
            )
        else:
            self._namer = OfflineRuleEventNamer(self._gazetteer)

    def organize_run(
        self,
        run_id: int,
        *,
        categories: list[str] | tuple[str, ...] | None = None,
    ) -> OrganizerSummary:
        """Cluster kept camera photos/videos by temporal/GPS events & segregate Screenshots cleanly."""
        t0 = time.perf_counter()

        # Reset previous cluster assignments for idempotency
        with self._db.transaction() as conn:
            conn.execute("UPDATE files SET cluster_id = NULL WHERE run_id = ?", (run_id,))
            conn.execute("DELETE FROM event_clusters WHERE run_id = ?", (run_id,))

        from mitodam.core.gallery_classifier import detect_cultural_scene_tags

        run_rec = self._runs.get_run(run_id)
        root_path = run_rec.root_path if run_rec else ""

        selected = set(categories) if categories else None
        media_cats = [
            c for c in (FileCategory.PHOTO.value, FileCategory.VIDEO.value)
            if selected is None or c in selected
        ]
        include_screenshots = selected is None or FileCategory.SCREENSHOT.value in selected
        include_handwriting = selected is None or FileCategory.HANDWRITING.value in selected

        rows = []
        if media_cats:
            placeholders = ",".join("?" for _ in media_cats)
            with self._db.read_cursor() as cur:
                rows = cur.execute(
                    f"""
                    SELECT file_id, rel_path, parent_rel_dir, filename, category, resolved_datetime,
                           gps_lat, gps_lon, camera_model, scene_tags
                    FROM files
                    WHERE run_id = ?
                      AND is_keeper = 1
                      AND (is_sidecar = 0 OR paired_master_id IS NULL)
                      AND category IN ({placeholders})
                    ORDER BY COALESCE(resolved_datetime, '9999-12-31T23:59:59Z') ASC, file_id ASC
                    """,
                    (run_id, *media_cats),
                ).fetchall()

        people_by_file: dict[int, list[str]] = defaultdict(list)
        try:
            with self._db.read_cursor() as cur:
                prows = cur.execute(
                    """
                    SELECT DISTINCT fs.file_id, pp.display_name
                    FROM face_sightings fs
                    JOIN people_profiles pp ON pp.person_id = fs.person_id
                    WHERE fs.run_id = ? AND pp.is_user_named = 1
                    """,
                    (run_id,),
                ).fetchall()
            for pr in prows:
                people_by_file[int(pr["file_id"])].append(str(pr["display_name"]))
        except Exception:
            pass

        screenshot_rows = []
        if include_screenshots:
            with self._db.read_cursor() as cur:
                screenshot_rows = cur.execute(
                    """
                    SELECT file_id, resolved_datetime
                    FROM files
                    WHERE run_id = ?
                      AND is_keeper = 1
                      AND (is_sidecar = 0 OR paired_master_id IS NULL)
                      AND category = ?
                    ORDER BY COALESCE(resolved_datetime, '9999-12-31T23:59:59Z') ASC, file_id ASC
                    """,
                    (run_id, FileCategory.SCREENSHOT.value),
                ).fetchall()

        handwriting_rows = []
        if include_handwriting:
            with self._db.read_cursor() as cur:
                handwriting_rows = cur.execute(
                    """
                    SELECT file_id, resolved_datetime
                    FROM files
                    WHERE run_id = ?
                      AND is_keeper = 1
                      AND (is_sidecar = 0 OR paired_master_id IS NULL)
                      AND category = ?
                    ORDER BY COALESCE(resolved_datetime, '9999-12-31T23:59:59Z') ASC, file_id ASC
                    """,
                    (run_id, FileCategory.HANDWRITING.value),
                ).fetchall()

        if not rows and not screenshot_rows and not handwriting_rows:
            return OrganizerSummary(run_id, 0, 0, round(time.perf_counter() - t0, 3))

        # Partition into dated vs. undated media
        dated_items: list[tuple[datetime, dict[str, object]]] = []
        undated_items: list[dict[str, object]] = []
        for r in rows:
            rec = dict(r)
            raw_dt = rec.get("resolved_datetime")
            parsed: datetime | None = None
            if raw_dt:
                try:
                    parsed = datetime.fromisoformat(str(raw_dt).replace("Z", "+00:00"))
                except ValueError:
                    parsed = None
            if parsed is not None:
                dated_items.append((parsed, rec))
            else:
                undated_items.append(rec)

        from mitodam.core.event_clustering import ClusterItem, cluster_event_items

        dated_by_id: dict[int, tuple[datetime, dict[str, object]]] = {}
        cluster_inputs: list[ClusterItem] = []
        for dt, rec in dated_items:
            fid = int(rec["file_id"])
            dated_by_id[fid] = (dt, rec)
            stags: tuple[str, ...] = ()
            if rec.get("scene_tags"):
                try:
                    stags = tuple(json.loads(str(rec["scene_tags"])))
                except (ValueError, TypeError):
                    stags = ()
            cluster_inputs.append(
                ClusterItem(
                    file_id=fid,
                    dt=dt,
                    gps_lat=float(rec["gps_lat"]) if rec["gps_lat"] is not None else None,
                    gps_lon=float(rec["gps_lon"]) if rec["gps_lon"] is not None else None,
                    scene_tags=stags,
                )
            )

        grouped_items = cluster_event_items(
            cluster_inputs,
            gap_hours=self._settings.temporal_gap_hours,
            midnight_gap_hours=self._settings.midnight_gap_hours,
            gps_split_meters=self._settings.resolved_gps_split_meters,
        )
        raw_clusters: list[list[tuple[datetime, dict[str, object]]]] = [
            [dated_by_id[ci.file_id] for ci in grp] for grp in grouped_items
        ]

        # Pre-compute rich cultural/burst/people ClusterSummary per raw cluster (+ multi-day wedding arc cohesion)
        cluster_summaries: list[ClusterSummary] = []
        scene_backfill: list[tuple[str, int]] = []

        for cluster in raw_clusters:
            start_dt = cluster[0][0]
            end_dt = cluster[-1][0]
            span_min = max(1.0, (end_dt - start_dt).total_seconds() / 60.0)
            burst_density = round(len(cluster) / span_min, 3)

            lats = [float(rec["gps_lat"]) for _, rec in cluster if rec["gps_lat"] is not None]
            lons = [float(rec["gps_lon"]) for _, rec in cluster if rec["gps_lon"] is not None]
            c_lat = round(sum(lats) / len(lats), 6) if lats else None
            c_lon = round(sum(lons) / len(lons), 6) if lons else None
            loc_label = (
                self._gazetteer.reverse_geocode(c_lat, c_lon)
                if c_lat is not None and c_lon is not None
                else None
            )

            hint_counter: Counter[str] = Counter()
            cam_counter: Counter[str] = Counter()
            scene_counter: Counter[str] = Counter()
            people_counter: Counter[str] = Counter()
            photo_cnt = 0
            video_cnt = 0

            # Sample up to 6 representative assets across photos & video keyframes for pixel-level cultural scene cues
            step = max(1, len(cluster) // 6)
            pixel_sample_indices = set(range(0, len(cluster), step))

            for idx_in_c, (_dt_item, rec) in enumerate(cluster):
                fid = int(rec["file_id"])
                is_vid = rec["category"] == FileCategory.VIDEO.value
                if not is_vid:
                    photo_cnt += 1
                else:
                    video_cnt += 1

                hint = _extract_meaningful_folder_hint(str(rec["parent_rel_dir"]))
                if hint:
                    hint_counter[hint] += 1
                if rec["camera_model"]:
                    cam_counter[str(rec["camera_model"])] += 1
                for p_name in people_by_file.get(fid, ()):
                    people_counter[p_name] += 1

                file_scenes: list[str] = []
                if rec.get("scene_tags"):
                    try:
                        file_scenes = list(json.loads(str(rec["scene_tags"])))
                    except (ValueError, TypeError):
                        file_scenes = []
                elif root_path:
                    full_media = join_rel_path(root_path, str(rec["rel_path"]))
                    tax_scenes = match_taxonomy_event_tags(
                        str(rec.get("filename") or ""),
                        str(rec["parent_rel_dir"]),
                    )
                    cv_scenes = detect_cultural_scene_tags(
                        full_media,
                        filename=str(rec.get("filename") or ""),
                        parent_rel_dir=str(rec["parent_rel_dir"]),
                        is_video=is_vid,
                        inspect_pixels=(idx_in_c in pixel_sample_indices),
                    )
                    # Specific Indian/global taxonomy events (e.g. Diwali, Sankranti_Pongal, Holi,
                    # Ugadi, Temple_Pilgrimage, Graduation) take priority over a generic "Festival" bucket,
                    # while preserving specific pixel-detected wedding rituals (Haldi, Sangeet, Muhurtham).
                    specific_cv = [s for s in cv_scenes if s not in ("Festival", "Religious_Festival")]
                    merged_scenes: list[str] = []
                    for tag in [*specific_cv, *tax_scenes, *cv_scenes]:
                        if tag not in merged_scenes:
                            merged_scenes.append(tag)
                    file_scenes = merged_scenes
                    if file_scenes:
                        scene_backfill.append((json.dumps(file_scenes), fid))
                else:
                    file_scenes = match_taxonomy_event_tags(
                        str(rec.get("filename") or ""),
                        str(rec["parent_rel_dir"]),
                    )

                for st_tag in file_scenes:
                    scene_counter[st_tag] += 1

            cluster_summaries.append(
                ClusterSummary(
                    start_dt=start_dt,
                    end_dt=end_dt,
                    file_count=len(cluster),
                    photo_count=photo_cnt,
                    video_count=video_cnt,
                    centroid_lat=c_lat,
                    centroid_lon=c_lon,
                    location_label=loc_label,
                    folder_hints=tuple(h for h, _ in hint_counter.most_common(3)),
                    camera_models=tuple(c for c, _ in cam_counter.most_common(3)),
                    burst_density_per_min=burst_density,
                    scene_tags=tuple(s for s, _ in scene_counter.most_common(3)),
                    people_names=tuple(p for p, _ in people_counter.most_common(3)),
                )
            )

        # Multi-day Indian wedding ritual cohesion: if >=2 wedding rituals occur within 5 days,
        # tag unlabeled high-burst sibling clusters inside that same 5-day window as Wedding_Celebration
        wedding_indices = [
            i for i, cs in enumerate(cluster_summaries)
            if any(t in _WEDDING_RITUAL_TAGS for t in cs.scene_tags)
        ]
        if len(wedding_indices) >= 2:
            for i, cs in enumerate(cluster_summaries):
                if cs.scene_tags or cs.folder_hints:
                    continue
                if any(abs((cs.start_dt - cluster_summaries[w].start_dt).total_seconds()) <= 5 * 86400 for w in wedding_indices):
                    cluster_summaries[i].scene_tags = ("Wedding_Celebration",)

        used_target_dirs: set[str] = set()
        clusters_created = 0
        media_assigned = 0

        with self._db.transaction() as conn:
            if scene_backfill:
                conn.executemany(
                    "UPDATE files SET scene_tags = ? WHERE file_id = ?",
                    scene_backfill,
                )

            for cluster, summary in zip(raw_clusters, cluster_summaries):
                start_dt = summary.start_dt
                end_dt = summary.end_dt
                c_lat = summary.centroid_lat
                c_lon = summary.centroid_lon
                loc_label = summary.location_label
                event_title, namer_source = self._namer.name_event(summary)
                if self._settings.use_event_subfolders:
                    base_rel_dir = build_event_rel_dir(start_dt, event_title)
                    target_rel_dir = base_rel_dir
                    suffix = 2
                    while target_rel_dir.lower() in used_target_dirs:
                        target_rel_dir = f"{base_rel_dir}_Part{suffix}"
                        suffix += 1
                    used_target_dirs.add(target_rel_dir.lower())
                else:
                    # Pure Year -> Month (YYYY\MM_MonthName) sorting
                    target_rel_dir = sanitize_rel_path(
                        f"{start_dt.year:04d}\\{start_dt.month:02d}_{_MONTH_NAMES[start_dt.month]}"
                    )

                cur = conn.execute(
                    """
                    INSERT INTO event_clusters (
                        run_id, start_utc, end_utc, centroid_lat, centroid_lon,
                        location_label, event_name, namer_source, target_rel_dir, file_count
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        start_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        end_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        c_lat,
                        c_lon,
                        loc_label,
                        event_title,
                        namer_source,
                        target_rel_dir,
                        len(cluster),
                    ),
                )
                cluster_id = int(cur.lastrowid)
                conn.executemany(
                    "UPDATE files SET cluster_id = ? WHERE file_id = ?",
                    [(cluster_id, int(rec["file_id"])) for _, rec in cluster],
                )
                clusters_created += 1
                media_assigned += len(cluster)

            # Handle completely undated media in a clean _Undated bucket
            if undated_items:
                cur = conn.execute(
                    """
                    INSERT INTO event_clusters (
                        run_id, start_utc, end_utc, centroid_lat, centroid_lon,
                        location_label, event_name, namer_source, target_rel_dir, file_count
                    ) VALUES (?, '0000-00-00T00:00:00Z', '0000-00-00T00:00:00Z', NULL, NULL,
                              NULL, 'Undated_Media', 'RULE', 'Undated\\00_Unknown\\Undated_Media', ?)
                    """,
                    (run_id, len(undated_items)),
                )
                cid = int(cur.lastrowid)
                conn.executemany(
                    "UPDATE files SET cluster_id = ? WHERE file_id = ?",
                    [(cid, int(rec["file_id"])) for rec in undated_items],
                )
                clusters_created += 1
                media_assigned += len(undated_items)

            # Dedicated Screenshots Segregation: Screenshots\<Year>\<MM_MonthName> (never mixed into camera albums)
            if screenshot_rows:
                ss_buckets: dict[str, list[int]] = {}
                for sr in screenshot_rows:
                    raw_dt = sr["resolved_datetime"]
                    parsed_ss: datetime | None = None
                    if raw_dt:
                        try:
                            parsed_ss = datetime.fromisoformat(str(raw_dt).replace("Z", "+00:00"))
                        except ValueError:
                            parsed_ss = None
                    if parsed_ss is not None:
                        rel_dir = f"Screenshots\\{parsed_ss.year:04d}\\{parsed_ss.month:02d}_{_MONTH_NAMES[parsed_ss.month]}"
                    else:
                        rel_dir = "Screenshots\\Undated"
                    ss_buckets.setdefault(rel_dir, []).append(int(sr["file_id"]))

                for rel_dir, fids in sorted(ss_buckets.items()):
                    cur = conn.execute(
                        """
                        INSERT INTO event_clusters (
                            run_id, start_utc, end_utc, centroid_lat, centroid_lon,
                            location_label, event_name, namer_source, target_rel_dir, file_count
                        ) VALUES (?, '0000-00-00T00:00:00Z', '0000-00-00T00:00:00Z', NULL, NULL,
                                  NULL, 'Screenshots', 'SCREENSHOT_SEGREGATION', ?, ?)
                        """,
                        (run_id, rel_dir, len(fids)),
                    )
                    cid = int(cur.lastrowid)
                    conn.executemany(
                        "UPDATE files SET cluster_id = ? WHERE file_id = ?",
                        [(cid, fid) for fid in fids],
                    )
                    clusters_created += 1
                    media_assigned += len(fids)

            # Dedicated Handwriting Segregation: Handwriting\<Year>\<MM_MonthName>
            if handwriting_rows:
                hw_buckets: dict[str, list[int]] = {}
                for hr in handwriting_rows:
                    raw_dt = hr["resolved_datetime"]
                    parsed_hw: datetime | None = None
                    if raw_dt:
                        try:
                            parsed_hw = datetime.fromisoformat(str(raw_dt).replace("Z", "+00:00"))
                        except ValueError:
                            parsed_hw = None
                    if parsed_hw is not None:
                        rel_dir = f"Handwriting\\{parsed_hw.year:04d}\\{parsed_hw.month:02d}_{_MONTH_NAMES[parsed_hw.month]}"
                    else:
                        rel_dir = "Handwriting\\Undated"
                    hw_buckets.setdefault(rel_dir, []).append(int(hr["file_id"]))

                for rel_dir, fids in sorted(hw_buckets.items()):
                    cur = conn.execute(
                        """
                        INSERT INTO event_clusters (
                            run_id, start_utc, end_utc, centroid_lat, centroid_lon,
                            location_label, event_name, namer_source, target_rel_dir, file_count
                        ) VALUES (?, '0000-00-00T00:00:00Z', '0000-00-00T00:00:00Z', NULL, NULL,
                                  NULL, 'Handwriting', 'HANDWRITING_SEGREGATION', ?, ?)
                        """,
                        (run_id, rel_dir, len(fids)),
                    )
                    cid = int(cur.lastrowid)
                    conn.executemany(
                        "UPDATE files SET cluster_id = ? WHERE file_id = ?",
                        [(cid, fid) for fid in fids],
                    )
                    clusters_created += 1
                    media_assigned += len(fids)

        return OrganizerSummary(
            run_id=run_id,
            clusters_created=clusters_created,
            media_assigned=media_assigned,
            elapsed_seconds=round(time.perf_counter() - t0, 3),
        )
