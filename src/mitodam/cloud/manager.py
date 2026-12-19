"""Cloud manager (Build 3) — connect / sync / dry-run / apply / rollback /
disconnect, all journaled, all opt-in.

Rules enforced here:
- No provider is on until the user turns it on. Turning one on never turns
  on another.
- Read-only by default. Physical moves / album creation need a second,
  explicit consent (``allow_writes=True`` on the plan step).
- Every physical move is previewed (dry-run), journaled, and reversible:
  applying a move records the reverse (move back to the old parent), and
  ``rollback`` executes those reverses in reverse order.
- Disconnect deletes the local token and calls the provider's revoke
  endpoint. The local library is untouched by a disconnect.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from mitodam.cloud.catalogue import CloudCatalogue, virtual_folder_for
from mitodam.cloud.models import CloudItem, CloudJournalEntry, ProviderId
from mitodam.cloud.providers import CloudProvider
from mitodam.cloud.token_store import InMemoryTokenStore, TokenStore


@dataclass
class CloudMovePlan:
    """One previewed cloud action, not yet applied."""

    item: CloudItem
    action: str  # "move" | "album_create"
    target_parent_id: str | None = None
    target_name: str | None = None
    album_name: str | None = None
    # Reverse action, filled in when the plan is built.
    reverse_parent_id: str | None = None


@dataclass
class CloudManager:
    token_store: TokenStore = field(default_factory=InMemoryTokenStore)
    _providers: dict[ProviderId, CloudProvider] = field(default_factory=dict)
    _catalogues: dict[ProviderId, CloudCatalogue] = field(default_factory=dict)
    journal: list[CloudJournalEntry] = field(default_factory=list)
    # Applied moves, newest last — rollback walks this in reverse.
    _applied: list[CloudMovePlan] = field(default_factory=list)

    def connect(
        self,
        provider: CloudProvider,
        *,
        account: str,
        access_token: str,
        refresh_token: str,
    ) -> CloudCatalogue:
        """Record an OAuth session the user completed in the system browser.
        MitoDAM never asks for a password — the tokens arrive from the
        provider's own sign-in flow."""
        self.token_store.put(provider.provider_id.value, account, access_token, refresh_token)
        self._providers[provider.provider_id] = provider
        catalogue = CloudCatalogue(provider=provider)
        self._catalogues[provider.provider_id] = catalogue
        self.journal.append(
            CloudJournalEntry(
                provider=provider.provider_id,
                action="connect",
                item_id="",
                detail=f"connected account {account} (tokens in credential store)",
            )
        )
        return catalogue

    def disconnect(self, provider_id: ProviderId, *, account: str) -> None:
        provider = self._providers.get(provider_id)
        if provider is not None:
            try:
                provider.revoke()
            except Exception:
                # Revoke is best-effort; the local token is always deleted.
                pass
        self.token_store.delete(provider_id.value, account)
        self._providers.pop(provider_id, None)
        self._catalogues.pop(provider_id, None)
        self.journal.append(
            CloudJournalEntry(
                provider=provider_id,
                action="disconnect",
                item_id="",
                detail=f"disconnected account {account}; local token deleted, revoke requested",
            )
        )

    def sync(self, provider_id: ProviderId) -> int:
        catalogue = self._catalogues[provider_id]
        added = catalogue.sync()
        self.journal.extend(catalogue.journal[-1:])
        return added

    def dry_run_plan(
        self,
        provider_id: ProviderId,
        *,
        allow_writes: bool = False,
    ) -> list[CloudMovePlan]:
        """Preview the physical actions for a synced catalogue: move each
        item into its virtual event folder (Drive/OneDrive) or create one
        album per event (Google Photos). Returns plans only — nothing is
        applied, and with ``allow_writes=False`` the plan is empty by
        design: physical moves need a second, explicit consent."""
        if not allow_writes:
            return []
        catalogue = self._catalogues[provider_id]
        provider = self._providers[provider_id]
        plans: list[CloudMovePlan] = []
        for folder, items in catalogue.virtual_folders().items():
            event = folder.rsplit("_", 1)[-1] if "_" in folder else folder
            for item in items:
                if provider.info.supports_folders:
                    plans.append(
                        CloudMovePlan(
                            item=item,
                            action="move",
                            target_parent_id=f"folder:{folder}",
                            reverse_parent_id=item.parent_id,
                        )
                    )
                elif provider.info.supports_albums:
                    plans.append(
                        CloudMovePlan(
                            item=item,
                            action="album_create",
                            album_name=event,
                            reverse_parent_id=item.parent_id,
                        )
                    )
        return plans

    def apply_plan(self, provider_id: ProviderId, plans: list[CloudMovePlan]) -> int:
        provider = self._providers[provider_id]
        applied = 0
        for plan in plans:
            if plan.action == "move":
                provider.move_item(plan.item, plan.target_parent_id, plan.target_name)
            elif plan.action == "album_create":
                provider.create_album(plan.album_name or "Untitled_Event")
            self._applied.append(plan)
            self.journal.append(
                CloudJournalEntry(
                    provider=provider_id,
                    action=plan.action,
                    item_id=plan.item.item_id,
                    detail=f"{plan.action} -> {plan.target_parent_id or plan.album_name}",
                    reversible=True,
                    reverse_detail=f"move back to parent {plan.reverse_parent_id!r}",
                )
            )
            applied += 1
        return applied

    def rollback(self, provider_id: ProviderId) -> int:
        """Move back every applied move for this provider, newest first."""
        provider = self._providers[provider_id]
        undone = 0
        for plan in reversed(self._applied):
            if plan.item.provider != provider_id or plan.action != "move":
                continue
            provider.move_item(plan.item, plan.reverse_parent_id)
            undone += 1
        self._applied = [p for p in self._applied if p.item.provider != provider_id]
        self.journal.append(
            CloudJournalEntry(
                provider=provider_id,
                action="rollback",
                item_id="",
                detail=f"moved back {undone} items",
            )
        )
        return undone

    def virtual_folders(self, provider_id: ProviderId) -> dict[str, list[CloudItem]]:
        return self._catalogues[provider_id].virtual_folders()
