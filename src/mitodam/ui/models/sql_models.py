"""Virtualized SQLite-backed QAbstractTableModel implementations (low RAM for 500K+ rows)."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt

from mitodam.db.connection import DatabaseManager
from mitodam.ui.theme.tokens import format_bytes


class DuplicateGroupModel(QAbstractTableModel):
    """Virtualized SQLite table model for Exact + Visual Identity duplicate groups."""

    HEADERS = ("Match Reason", "Files", "Reclaimable")

    def __init__(self, db: DatabaseManager, parent=None) -> None:
        super().__init__(parent)
        self._db = db
        self._run_id: int | None = None
        self._match_filter: str | None = None  # None | 'EXACT' | 'VISUAL'
        self._total_rows: int = 0
        self._page_size = 200
        self._cache: OrderedDict[int, list[dict[str, Any]]] = OrderedDict()

    def set_run(self, run_id: int | None, match_filter: str | None = None) -> None:
        self.beginResetModel()
        self._run_id = run_id
        self._match_filter = match_filter
        self._cache.clear()
        self._total_rows = self._query_count()
        self.endResetModel()

    def _query_count(self) -> int:
        if self._run_id is None:
            return 0
        with self._db.read_cursor() as cur:
            if self._match_filter:
                row = cur.execute(
                    "SELECT COUNT(*) AS c FROM duplicate_groups WHERE run_id = ? AND match_type = ?",
                    (self._run_id, self._match_filter),
                ).fetchone()
            else:
                row = cur.execute(
                    "SELECT COUNT(*) AS c FROM duplicate_groups WHERE run_id = ?",
                    (self._run_id,),
                ).fetchone()
        return int(row["c"]) if row else 0

    def _get_row(self, row_idx: int) -> dict[str, Any] | None:
        if self._run_id is None or row_idx < 0 or row_idx >= self._total_rows:
            return None
        page_idx = row_idx // self._page_size
        offset_in_page = row_idx % self._page_size
        page = self._cache.get(page_idx)
        if page is None:
            with self._db.read_cursor() as cur:
                if self._match_filter:
                    rows = cur.execute(
                        """
                        SELECT group_id, match_type, match_reason, similarity_score, file_count, reclaimable_bytes
                        FROM duplicate_groups
                        WHERE run_id = ? AND match_type = ?
                        ORDER BY reclaimable_bytes DESC, group_id ASC
                        LIMIT ? OFFSET ?
                        """,
                        (self._run_id, self._match_filter, self._page_size, page_idx * self._page_size),
                    ).fetchall()
                else:
                    rows = cur.execute(
                        """
                        SELECT group_id, match_type, match_reason, similarity_score, file_count, reclaimable_bytes
                        FROM duplicate_groups
                        WHERE run_id = ?
                        ORDER BY reclaimable_bytes DESC, group_id ASC
                        LIMIT ? OFFSET ?
                        """,
                        (self._run_id, self._page_size, page_idx * self._page_size),
                    ).fetchall()
            page = [dict(r) for r in rows]
            self._cache[page_idx] = page
            if len(self._cache) > 12:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(page_idx)
        return page[offset_in_page] if offset_in_page < len(page) else None

    def group_info_at(self, row_idx: int) -> dict[str, Any] | None:
        return self._get_row(row_idx)

    def group_id_at(self, row_idx: int) -> int | None:
        rec = self._get_row(row_idx)
        return int(rec["group_id"]) if rec else None

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else self._total_rows

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.HEADERS)

    def headerData(self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal:
            return self.HEADERS[section]
        return None

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or role != Qt.ItemDataRole.DisplayRole:
            return None
        rec = self._get_row(index.row())
        if rec is None:
            return None
        col = index.column()
        if col == 0:
            reason = rec.get("match_reason")
            if reason:
                return str(reason)
            return "100% Exact Byte Match" if rec["match_type"] == "EXACT" else f"{float(rec['similarity_score']):.0f}% Visual Match"
        if col == 1:
            return f"{int(rec['file_count'])}"
        if col == 2:
            return format_bytes(int(rec["reclaimable_bytes"]))
        return None


class DryRunPlanModel(QAbstractTableModel):
    """Virtualized SQLite table model for Dry-Run Before -> After plan preview."""

    HEADERS = ("Apply", "Action", "Before (Original Path)", "After (Proposed Path)", "Size")

    def __init__(self, db: DatabaseManager, parent=None) -> None:
        super().__init__(parent)
        self._db = db
        self._run_id: int | None = None
        self._action_filter: str | None = None  # None | 'MOVE_RENAME' | 'QUARANTINE'
        self._total_rows: int = 0
        self._page_size = 250
        self._cache: OrderedDict[int, list[dict[str, Any]]] = OrderedDict()

    def set_run(self, run_id: int | None, action_filter: str | None = None) -> None:
        self.beginResetModel()
        self._run_id = run_id
        self._action_filter = action_filter
        self._cache.clear()
        self._total_rows = self._query_count()
        self.endResetModel()

    def _query_count(self) -> int:
        if self._run_id is None:
            return 0
        with self._db.read_cursor() as cur:
            if self._action_filter:
                row = cur.execute(
                    "SELECT COUNT(*) AS c FROM plan_items WHERE run_id = ? AND action_type = ?",
                    (self._run_id, self._action_filter),
                ).fetchone()
            else:
                row = cur.execute(
                    "SELECT COUNT(*) AS c FROM plan_items WHERE run_id = ? AND action_type != 'SKIP'",
                    (self._run_id,),
                ).fetchone()
        return int(row["c"]) if row else 0

    def _get_row(self, row_idx: int) -> dict[str, Any] | None:
        if self._run_id is None or row_idx < 0 or row_idx >= self._total_rows:
            return None
        page_idx = row_idx // self._page_size
        offset = row_idx % self._page_size
        page = self._cache.get(page_idx)
        if page is None:
            with self._db.read_cursor() as cur:
                if self._action_filter:
                    rows = cur.execute(
                        """
                        SELECT plan_id, action_type, src_path, dst_path, bytes_affected, is_enabled
                        FROM plan_items
                        WHERE run_id = ? AND action_type = ?
                        ORDER BY plan_id ASC
                        LIMIT ? OFFSET ?
                        """,
                        (self._run_id, self._action_filter, self._page_size, page_idx * self._page_size),
                    ).fetchall()
                else:
                    rows = cur.execute(
                        """
                        SELECT plan_id, action_type, src_path, dst_path, bytes_affected, is_enabled
                        FROM plan_items
                        WHERE run_id = ? AND action_type != 'SKIP'
                        ORDER BY plan_id ASC
                        LIMIT ? OFFSET ?
                        """,
                        (self._run_id, self._page_size, page_idx * self._page_size),
                    ).fetchall()
            page = [dict(r) for r in rows]
            self._cache[page_idx] = page
            if len(self._cache) > 12:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(page_idx)
        return page[offset] if offset < len(page) else None

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else self._total_rows

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.HEADERS)

    def headerData(self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal:
            return self.HEADERS[section]
        return None

    def flags(self, index: QModelIndex) -> Qt.ItemFlag:
        base = super().flags(index)
        if index.column() == 0:
            return base | Qt.ItemFlag.ItemIsUserCheckable
        return base

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        rec = self._get_row(index.row())
        if rec is None:
            return None
        col = index.column()
        if col == 0 and role == Qt.ItemDataRole.CheckStateRole:
            return Qt.CheckState.Checked if int(rec["is_enabled"]) else Qt.CheckState.Unchecked
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if col == 1:
            return "Quarantine Dup" if rec["action_type"] == "QUARANTINE" else "Restructure"
        if col == 2:
            return str(rec["src_path"])
        if col == 3:
            return str(rec["dst_path"])
        if col == 4:
            return format_bytes(int(rec["bytes_affected"]))
        return None

    def setData(self, index: QModelIndex, value: Any, role: int = Qt.ItemDataRole.EditRole) -> bool:
        if index.column() != 0 or role != Qt.ItemDataRole.CheckStateRole:
            return False
        rec = self._get_row(index.row())
        if rec is None:
            return False
        enabled = 1 if value == Qt.CheckState.Checked.value or value == Qt.CheckState.Checked else 0
        with self._db.transaction() as conn:
            conn.execute(
                "UPDATE plan_items SET is_enabled = ? WHERE plan_id = ?",
                (enabled, int(rec["plan_id"])),
            )
        rec["is_enabled"] = enabled
        self.dataChanged.emit(index, index, [Qt.ItemDataRole.CheckStateRole])
        return True
