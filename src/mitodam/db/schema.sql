-- MitoDAM SQLite WAL Schema (v1)
-- Engineered for 4TB-8TB drives (500,000-2,000,000+ files) under <500MB RAM.

-- 1. Physical / Logical Volumes (persisted across drive letter changes)
CREATE TABLE IF NOT EXISTS volumes (
    volume_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    serial_number    TEXT NOT NULL UNIQUE,
    drive_letter     TEXT NOT NULL,
    label            TEXT,
    filesystem       TEXT NOT NULL,
    partition_style  TEXT,
    media_type       TEXT,
    total_bytes      INTEGER NOT NULL,
    free_bytes       INTEGER NOT NULL,
    last_seen_utc    TEXT NOT NULL
);

-- 2. Pipeline Runs (tracks pause/resume state, volume coverage & rollback scope)
CREATE TABLE IF NOT EXISTS scan_runs (
    run_id               INTEGER PRIMARY KEY AUTOINCREMENT,
    volume_id            INTEGER NOT NULL REFERENCES volumes(volume_id),
    root_path            TEXT NOT NULL,
    target_root          TEXT,
    recovery_root        TEXT,
    status               TEXT NOT NULL,
    similarity_threshold REAL NOT NULL DEFAULT 90.0,
    total_files_found    INTEGER NOT NULL DEFAULT 0,
    total_bytes_found    INTEGER NOT NULL DEFAULT 0,
    volume_total_bytes   INTEGER NOT NULL DEFAULT 0,
    volume_used_bytes    INTEGER NOT NULL DEFAULT 0,
    excluded_dirs_count  INTEGER NOT NULL DEFAULT 0,
    excluded_files_count INTEGER NOT NULL DEFAULT 0,
    unreadable_count     INTEGER NOT NULL DEFAULT 0,
    is_full_volume_scan  INTEGER NOT NULL DEFAULT 1,
    scan_engine          TEXT NOT NULL DEFAULT 'SCANDIR_BFS',
    reclaimable_bytes    INTEGER NOT NULL DEFAULT 0,
    started_utc          TEXT NOT NULL,
    updated_utc          TEXT NOT NULL,
    completed_utc        TEXT
);

-- 3. Pause/Resume BFS Directory Queue (Module 1 checkpointing)
CREATE TABLE IF NOT EXISTS scan_queue (
    queue_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id           INTEGER NOT NULL REFERENCES scan_runs(run_id) ON DELETE CASCADE,
    dir_path         TEXT NOT NULL,
    status           TEXT NOT NULL DEFAULT 'PENDING',
    error_message    TEXT,
    UNIQUE(run_id, dir_path)
);

-- 4. Duplicate Groups (Exact 100% + Visual Identity 75%-100%)
CREATE TABLE IF NOT EXISTS duplicate_groups (
    group_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id            INTEGER NOT NULL REFERENCES scan_runs(run_id) ON DELETE CASCADE,
    match_type        TEXT NOT NULL,
    match_reason      TEXT,
    similarity_score  REAL NOT NULL,
    keeper_file_id    INTEGER,
    file_count        INTEGER NOT NULL DEFAULT 0,
    reclaimable_bytes INTEGER NOT NULL DEFAULT 0
);

-- 5. Temporal & GPS Event Clusters (Module 4)
CREATE TABLE IF NOT EXISTS event_clusters (
    cluster_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id           INTEGER NOT NULL REFERENCES scan_runs(run_id) ON DELETE CASCADE,
    start_utc        TEXT NOT NULL,
    end_utc          TEXT NOT NULL,
    centroid_lat     REAL,
    centroid_lon     REAL,
    location_label   TEXT,
    event_name       TEXT NOT NULL,
    namer_source     TEXT NOT NULL,
    target_rel_dir   TEXT NOT NULL,
    file_count       INTEGER NOT NULL DEFAULT 0
);

-- 6. Master File Catalog (500K-2M+ rows, indexed for streaming & deduplication)
CREATE TABLE IF NOT EXISTS files (
    file_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id            INTEGER NOT NULL REFERENCES scan_runs(run_id) ON DELETE CASCADE,
    rel_path          TEXT NOT NULL,
    parent_rel_dir    TEXT NOT NULL,
    filename          TEXT NOT NULL,
    extension         TEXT NOT NULL,
    category          TEXT NOT NULL,
    size_bytes        INTEGER NOT NULL,
    fs_ctime_utc      TEXT,
    fs_mtime_utc      TEXT,

    -- Tier 1 Exact Byte & Exact Pixel Hashing
    partial_blake3    BLOB,
    blake3_hash       BLOB,
    pixel_blake3      BLOB,

    -- Tier 2/3 Visual Fingerprinting & Neural Identity Embeddings
    phash             INTEGER,
    dhash             INTEGER,
    dhash_rot90       INTEGER,
    dhash_rot270      INTEGER,
    video_kf_hashes   BLOB,
    vision_embedding  BLOB,
    embedding_model   TEXT,
    is_screenshot     INTEGER NOT NULL DEFAULT 0,
    screenshot_reason TEXT,
    smart_tags        TEXT,
    scene_tags        TEXT,
    is_sidecar        INTEGER NOT NULL DEFAULT 0,
    paired_master_id  INTEGER REFERENCES files(file_id) ON DELETE SET NULL,
    width             INTEGER,
    height            INTEGER,
    sharpness_score   REAL,
    duration_ms       INTEGER,
    video_bitrate_kbps INTEGER,

    -- Metadata & Repair (Module 3)
    exif_datetime     TEXT,
    resolved_datetime TEXT,
    timestamp_source  TEXT,
    timestamp_confidence REAL,
    timestamp_audit_json TEXT,
    subsec_ms         INTEGER,
    gps_lat           REAL,
    gps_lon           REAL,
    location_source   TEXT,
    location_label    TEXT,
    camera_model      TEXT,

    -- Deduplication & Clustering Assignments
    dup_group_id      INTEGER REFERENCES duplicate_groups(group_id) ON DELETE SET NULL,
    is_keeper         INTEGER NOT NULL DEFAULT 1,
    keeper_score      REAL,
    quality_summary   TEXT,
    cluster_id        INTEGER REFERENCES event_clusters(cluster_id) ON DELETE SET NULL,

    -- Processing State
    scan_error        TEXT,
    UNIQUE(run_id, rel_path)
);

-- 7. Dry-Run Execution Plan (Before vs. After Preview)
CREATE TABLE IF NOT EXISTS plan_items (
    plan_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id           INTEGER NOT NULL REFERENCES scan_runs(run_id) ON DELETE CASCADE,
    file_id          INTEGER NOT NULL REFERENCES files(file_id) ON DELETE CASCADE,
    action_type      TEXT NOT NULL,
    src_path         TEXT NOT NULL,
    dst_path         TEXT NOT NULL,
    bytes_affected   INTEGER NOT NULL,
    bytes_reclaimed  INTEGER NOT NULL DEFAULT 0,
    is_enabled       INTEGER NOT NULL DEFAULT 1,
    conflict_note    TEXT
);

-- 8. Atomic Transaction Journal (Powers One-Click Undo / Rollback)
CREATE TABLE IF NOT EXISTS transaction_log (
    tx_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id           INTEGER NOT NULL REFERENCES scan_runs(run_id) ON DELETE CASCADE,
    plan_id          INTEGER REFERENCES plan_items(plan_id) ON DELETE SET NULL,
    seq_no           INTEGER NOT NULL,
    action_type      TEXT NOT NULL,
    src_path         TEXT NOT NULL,
    dst_path         TEXT NOT NULL,
    file_size        INTEGER,
    blake3_hex       TEXT,
    status           TEXT NOT NULL,
    error_message    TEXT,
    executed_utc     TEXT NOT NULL,
    rolled_back_utc  TEXT
);

-- 9. Persistent Learned / Reviewed Deduplication Decisions (remembered across runs)
CREATE TABLE IF NOT EXISTS dedup_decisions (
    decision_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    pair_key               TEXT NOT NULL UNIQUE,
    decision_type          TEXT NOT NULL,         -- KEEP_BOTH | PREFER_KEEPER
    keeper_fingerprint     TEXT,                  -- Preferred file blake3/pixel hash hex
    preferred_ext          TEXT,
    preferred_folder_hint  TEXT,
    notes                  TEXT,
    created_utc            TEXT NOT NULL
);

-- 10. Persistent Local People / Face Identity Index (persists across runs & years)
CREATE TABLE IF NOT EXISTS people_profiles (
    person_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    display_name        TEXT NOT NULL,
    is_user_named       INTEGER NOT NULL DEFAULT 0,
    prototype_embedding BLOB NOT NULL,
    model_tag           TEXT,
    sightings_count     INTEGER NOT NULL DEFAULT 0,
    first_seen_utc      TEXT,
    last_seen_utc       TEXT,
    cover_rel_path      TEXT,
    created_utc         TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS face_sightings (
    sighting_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id          INTEGER NOT NULL REFERENCES scan_runs(run_id) ON DELETE CASCADE,
    file_id         INTEGER NOT NULL REFERENCES files(file_id) ON DELETE CASCADE,
    person_id       INTEGER REFERENCES people_profiles(person_id) ON DELETE SET NULL,
    bbox_json       TEXT NOT NULL,
    confidence      REAL NOT NULL,
    face_embedding  BLOB NOT NULL,
    model_tag       TEXT,
    landmarks_json  TEXT,
    eyes_open_score REAL,
    is_video_frame  INTEGER NOT NULL DEFAULT 0
);

-- 11. Phase 1 (Master Plan): SigLIP 2 semantic embeddings + anchor scores.
-- 768-d float16 blob (1,536 bytes). model_tag versions the embedding so
-- vectors from different models/providers never mix in search.
CREATE TABLE IF NOT EXISTS semantic_embeddings (
    file_id       INTEGER PRIMARY KEY REFERENCES files(file_id) ON DELETE CASCADE,
    run_id        INTEGER NOT NULL REFERENCES scan_runs(run_id) ON DELETE CASCADE,
    model_tag     TEXT NOT NULL,
    embedding     BLOB NOT NULL,
    dim           INTEGER NOT NULL,
    utility_scores TEXT,
    updated_utc   TEXT NOT NULL
);

-- 12. Phase 1: two-signal Utilities verdicts. Stores ONLY utility_type,
-- status, method and scores — never OCR text, passport numbers or MRZ
-- strings (Master Plan Privacy Lock).
CREATE TABLE IF NOT EXISTS utility_verdicts (
    file_id             INTEGER NOT NULL REFERENCES files(file_id) ON DELETE CASCADE,
    run_id              INTEGER NOT NULL REFERENCES scan_runs(run_id) ON DELETE CASCADE,
    utility_type        TEXT NOT NULL,
    status              TEXT NOT NULL,
    confidence          REAL NOT NULL,
    signal1_score       REAL NOT NULL,
    verification_method TEXT NOT NULL,
    user_verified       INTEGER NOT NULL DEFAULT 0,
    updated_utc         TEXT NOT NULL,
    PRIMARY KEY (file_id, utility_type)
);

-- 13. Phase 2 (Master Plan): InsightFace People clustering.
-- persons/faces are the Master Plan schema; people_profiles/
-- face_sightings above are kept in sync (same person_id) for the
-- existing Gallery data path. model_tag versions every embedding so
-- vectors from different face models never cluster together.
CREATE TABLE IF NOT EXISTS persons (
    person_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    display_name        TEXT NOT NULL,
    is_user_named       INTEGER NOT NULL DEFAULT 0,
    prototype_embedding BLOB NOT NULL,
    model_tag           TEXT NOT NULL,
    sightings_count     INTEGER NOT NULL DEFAULT 0,
    first_seen_utc      TEXT,
    last_seen_utc       TEXT,
    cover_rel_path      TEXT,
    created_utc         TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS faces (
    face_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id          INTEGER NOT NULL REFERENCES scan_runs(run_id) ON DELETE CASCADE,
    file_id         INTEGER NOT NULL REFERENCES files(file_id) ON DELETE CASCADE,
    person_id       INTEGER REFERENCES persons(person_id) ON DELETE SET NULL,
    bbox_json       TEXT NOT NULL,
    landmarks_json  TEXT,
    det_score       REAL NOT NULL,
    arcface_vec     BLOB NOT NULL,
    model_tag       TEXT NOT NULL,
    eyes_open_score REAL,
    is_video_frame  INTEGER NOT NULL DEFAULT 0,
    created_utc     TEXT NOT NULL
);

-- Performance Indexes for 500,000+ File Workloads
CREATE INDEX IF NOT EXISTS idx_queue_run_status     ON scan_queue(run_id, status, queue_id);
CREATE INDEX IF NOT EXISTS idx_files_run_size       ON files(run_id, size_bytes);
CREATE INDEX IF NOT EXISTS idx_files_run_sidecar    ON files(run_id, paired_master_id) WHERE paired_master_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_face_sightings_run   ON face_sightings(run_id, file_id);
CREATE INDEX IF NOT EXISTS idx_face_sightings_pers  ON face_sightings(person_id);
CREATE INDEX IF NOT EXISTS idx_files_run_partial    ON files(run_id, size_bytes, partial_blake3) WHERE partial_blake3 IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_files_run_blake3     ON files(run_id, blake3_hash) WHERE blake3_hash IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_files_run_pixel      ON files(run_id, pixel_blake3) WHERE pixel_blake3 IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_files_run_category   ON files(run_id, category);
CREATE INDEX IF NOT EXISTS idx_files_run_parent_cat ON files(run_id, is_keeper, parent_rel_dir, category);
CREATE INDEX IF NOT EXISTS idx_files_run_cat_date   ON files(run_id, is_keeper, category, resolved_datetime);
CREATE INDEX IF NOT EXISTS idx_files_run_datetime   ON files(run_id, resolved_datetime);
CREATE INDEX IF NOT EXISTS idx_files_run_dupgroup   ON files(run_id, dup_group_id);
CREATE INDEX IF NOT EXISTS idx_files_run_cluster    ON files(run_id, cluster_id);
CREATE INDEX IF NOT EXISTS idx_plan_run_action      ON plan_items(run_id, action_type, is_enabled);
CREATE INDEX IF NOT EXISTS idx_tx_run_seq_desc      ON transaction_log(run_id, seq_no DESC);
CREATE INDEX IF NOT EXISTS idx_tx_run_status        ON transaction_log(run_id, status);
CREATE INDEX IF NOT EXISTS idx_semantic_run         ON semantic_embeddings(run_id, model_tag);
CREATE INDEX IF NOT EXISTS idx_utility_run_status   ON utility_verdicts(run_id, utility_type, status);
CREATE INDEX IF NOT EXISTS idx_faces_run_file       ON faces(run_id, file_id);
CREATE INDEX IF NOT EXISTS idx_faces_person         ON faces(person_id);
CREATE INDEX IF NOT EXISTS idx_persons_model_tag    ON persons(model_tag);
