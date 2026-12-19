"""OAuth token storage for the cloud phase.

Non-negotiable (plan §1.5): tokens live in Windows Credential Manager or a
DPAPI-encrypted local store, never in plain text in SQLite, never in a log,
never in a crash report. "Disconnect" deletes the local token and revokes
it at the provider.

The store is abstracted so the Linux sandbox tests use an in-memory store:
the Windows implementation is only reachable on Windows, and raises
``CloudError`` anywhere else instead of silently falling back to a file.
"""

from __future__ import annotations

import sys
from typing import Protocol

from mitodam.cloud.models import CloudError as _CloudError


class TokenStore(Protocol):
    """Minimal token-store interface: one entry per (provider, account)."""

    def put(self, provider: str, account: str, access_token: str, refresh_token: str) -> None: ...
    def get(self, provider: str, account: str) -> tuple[str, str] | None: ...
    def delete(self, provider: str, account: str) -> None: ...


class InMemoryTokenStore:
    """Test / sandbox store. Never used on a real machine for real tokens —
    it exists so the cloud logic can be tested without Windows or a network.
    """

    def __init__(self) -> None:
        self._store: dict[tuple[str, str], tuple[str, str]] = {}

    def put(self, provider: str, account: str, access_token: str, refresh_token: str) -> None:
        self._store[(provider, account)] = (access_token, refresh_token)

    def get(self, provider: str, account: str) -> tuple[str, str] | None:
        return self._store.get((provider, account))

    def delete(self, provider: str, account: str) -> None:
        self._store.pop((provider, account), None)


class WindowsCredentialManagerTokenStore:
    """Real store, Windows only, via advapi32 CredWriteW / CredReadW /
    CredDeleteW. Tokens are stored as Credential Manager generic
    credentials named ``MitoDAM/<provider>/<account>``.

    On any non-Windows platform every method raises ``CloudError`` — there
    is deliberately no file-based fallback, because a fallback would be a
    place where a token could end up in plain text.
    """

    def _require_windows(self) -> None:
        if sys.platform != "win32":
            raise _CloudError(
                "Windows Credential Manager token store is only available "
                "on Windows; use InMemoryTokenStore only in tests."
            )

    @staticmethod
    def _target(provider: str, account: str) -> str:
        return f"MitoDAM/{provider}/{account}"

    def put(self, provider: str, account: str, access_token: str, refresh_token: str) -> None:
        self._require_windows()
        import ctypes
        from ctypes import wintypes

        advapi32 = ctypes.windll.advapi32
        blob = (access_token + "\n" + refresh_token).encode("utf-16-le")

        class CREDENTIALW(ctypes.Structure):
            _fields_ = [
                ("Flags", wintypes.DWORD),
                ("Type", wintypes.DWORD),
                ("TargetName", wintypes.LPWSTR),
                ("Comment", wintypes.LPWSTR),
                ("LastWritten", wintypes.FILETIME),
                ("CredentialBlobSize", wintypes.DWORD),
                ("CredentialBlob", ctypes.POINTER(ctypes.c_byte)),
                ("Persist", wintypes.DWORD),
                ("AttributeCount", wintypes.DWORD),
                ("Attributes", ctypes.c_void_p),
                ("TargetAlias", wintypes.LPWSTR),
                ("UserName", wintypes.LPWSTR),
            ]

        cred = CREDENTIALW()
        cred.Flags = 0
        cred.Type = 1  # CRED_TYPE_GENERIC
        cred.TargetName = self._target(provider, account)
        cred.Comment = "MitoDAM cloud OAuth tokens"
        cred.CredentialBlobSize = len(blob)
        cred.CredentialBlob = ctypes.cast(
            ctypes.create_string_buffer(blob), ctypes.POINTER(ctypes.c_byte)
        )
        cred.Persist = 2  # CRED_PERSIST_LOCAL_MACHINE
        cred.UserName = account
        if not advapi32.CredWriteW(ctypes.byref(cred), 0):
            raise _CloudError("CredWriteW failed while storing cloud tokens.")

    def get(self, provider: str, account: str) -> tuple[str, str] | None:
        self._require_windows()
        import ctypes
        from ctypes import wintypes

        advapi32 = ctypes.windll.advapi32
        pcred = ctypes.c_void_p()
        if not advapi32.CredReadW(self._target(provider, account), 1, 0, ctypes.byref(pcred)):
            return None
        try:
            return self._read_blob(pcred)
        finally:
            advapi32.CredFree(pcred)

    def _read_blob(self, pcred: object) -> tuple[str, str] | None:
        import ctypes
        from ctypes import wintypes

        class CREDENTIALW(ctypes.Structure):
            _fields_ = [
                ("Flags", wintypes.DWORD),
                ("Type", wintypes.DWORD),
                ("TargetName", wintypes.LPWSTR),
                ("Comment", wintypes.LPWSTR),
                ("LastWritten", wintypes.FILETIME),
                ("CredentialBlobSize", wintypes.DWORD),
                ("CredentialBlob", ctypes.POINTER(ctypes.c_byte)),
                ("Persist", wintypes.DWORD),
                ("AttributeCount", wintypes.DWORD),
                ("Attributes", ctypes.c_void_p),
                ("TargetAlias", wintypes.LPWSTR),
                ("UserName", wintypes.LPWSTR),
            ]

        cred = ctypes.cast(pcred, ctypes.POINTER(CREDENTIALW)).contents
        raw = bytes(cred.CredentialBlob[: cred.CredentialBlobSize])
        text = raw.decode("utf-16-le", errors="strict")
        access, _, refresh = text.partition("\n")
        return (access, refresh)

    def delete(self, provider: str, account: str) -> None:
        self._require_windows()
        import ctypes

        advapi32 = ctypes.windll.advapi32
        advapi32.CredDeleteW(self._target(provider, account), 1, 0)
