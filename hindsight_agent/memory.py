"""Hindsight memory bank backends (Vectorize Hindsight API + persistent local store)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Protocol

from .models import Incident


def incident_tags(incident: Incident) -> list[str]:
    """Generate structured Hindsight bank tags for an incident."""
    tags = [
        f"service:{incident.service}",
        f"incident:{incident.id}",
    ]
    if incident.archetype:
        tags.append(f"archetype:{incident.archetype}")
    outcomes = sorted({att.outcome for att in incident.fix_attempts})
    for outcome in outcomes:
        tags.append(f"outcome:{outcome}")
    return tags


def incident_to_memory_text(incident: Incident) -> str:
    """Serialize an incident and its fix outcomes into a Hindsight retain document."""
    lines = [
        f"Incident ID: {incident.id}",
        f"Service: {incident.service}",
        f"Timestamp: {incident.timestamp.isoformat()}",
        f"Alert Signature: {incident.alert_signature}",
        f"Root Cause: {incident.root_cause}",
        f"Metrics: {json.dumps(incident.metrics, sort_keys=True)}",
        "Logs:",
        *[f"  - {log}" for log in incident.synthetic_logs],
        "Fix Attempts:",
    ]
    for att in incident.fix_attempts:
        lines.append(
            f"  - [{att.outcome.upper()}] {att.action} ({att.time_to_apply_sec:.0f}s): {att.reason}"
        )
    return "\n".join(lines)


class MemoryBackend(Protocol):
    """Abstraction over Vectorize Hindsight banks (retain, recall, reflect)."""

    @property
    def backend_name(self) -> str:
        ...

    @property
    def bank_id(self) -> str:
        ...

    def retain(self, incident: Incident) -> None:
        """Store or upsert an incident by document_id with tags."""
        ...

    def recall(self, query: str, tags: list[str] | None = None, limit: int = 10) -> list[str]:
        """Retrieve relevant memory text snippets from the bank."""
        ...

    def reflect(self, query: str, mission: str | None = None) -> str | None:
        """Synthesize reflections over the bank's accumulated memories."""
        ...

    def list_incidents(self) -> list[Incident]:
        """Return all structured incidents retained in this bank."""
        ...

    def get_incident(self, incident_id: str) -> Incident | None:
        ...

    def delete(self, incident_id: str) -> bool:
        """Remove a retained incident by ID. Returns True if it existed."""
        ...

    def clear(self) -> None:
        ...


class LocalHindsightBackend:
    """Persistent JSON-backed Hindsight bank implementing retain/recall/reflect semantics."""

    def __init__(
        self,
        bank_id: str = "modulas-ai-prod",
        persist_path: str | Path | None = None,
    ) -> None:
        self._bank_id = bank_id
        self._persist_path = Path(persist_path) if persist_path else None
        self._incidents: dict[str, Incident] = {}
        self._order: list[str] = []
        self._tags_by_doc: dict[str, list[str]] = {}
        self._load()

    @property
    def backend_name(self) -> str:
        return "local-hindsight-persistent" if self._persist_path else "local-hindsight-memory"

    @property
    def bank_id(self) -> str:
        return self._bank_id

    def _load(self) -> None:
        if not self._persist_path or not self._persist_path.exists():
            return
        try:
            raw = json.loads(self._persist_path.read_text(encoding="utf-8"))
            for item in raw.get("incidents", []):
                inc = Incident.model_validate(item)
                if inc.id not in self._incidents:
                    self._order.append(inc.id)
                self._incidents[inc.id] = inc
                self._tags_by_doc[inc.id] = incident_tags(inc)
        except Exception:
            # Start clean if file is corrupted or empty
            self._incidents.clear()
            self._order.clear()
            self._tags_by_doc.clear()

    def _save(self) -> None:
        if not self._persist_path:
            return
        self._persist_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "bank_id": self._bank_id,
            "incidents": [self._incidents[iid].model_dump(mode="json") for iid in self._order],
        }
        self._persist_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def retain(self, incident: Incident) -> None:
        """Upsert incident by document_id=incident.id so re-ingestion updates rather than duplicates."""
        if incident.id not in self._incidents:
            self._order.append(incident.id)
        self._incidents[incident.id] = incident
        self._tags_by_doc[incident.id] = incident_tags(incident)
        self._save()

    def recall(self, query: str, tags: list[str] | None = None, limit: int = 10) -> list[str]:
        q_terms = {tok for tok in query.lower().split() if len(tok) > 1}
        tag_set = set(tags or [])
        scored: list[tuple[int, str]] = []
        for iid in self._order:
            if tag_set and not (tag_set & set(self._tags_by_doc.get(iid, []))):
                continue
            text = incident_to_memory_text(self._incidents[iid])
            lower = text.lower()
            hits = sum(1 for t in q_terms if t in lower)
            if hits > 0 or not q_terms:
                scored.append((hits, text))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [text for _, text in scored[:limit]]

    def reflect(self, query: str, mission: str | None = None) -> str | None:
        # Local reflection is handled deterministically by IncidentResponseAgent._build_runbook_patch.
        return None

    def list_incidents(self) -> list[Incident]:
        return [self._incidents[iid] for iid in self._order]

    def get_incident(self, incident_id: str) -> Incident | None:
        return self._incidents.get(incident_id)

    def get_tags(self, incident_id: str) -> list[str]:
        return list(self._tags_by_doc.get(incident_id, []))

    def delete(self, incident_id: str) -> bool:
        if incident_id not in self._incidents:
            return False
        del self._incidents[incident_id]
        self._order = [iid for iid in self._order if iid != incident_id]
        self._tags_by_doc.pop(incident_id, None)
        self._save()
        return True

    def clear(self) -> None:
        self._incidents.clear()
        self._order.clear()
        self._tags_by_doc.clear()
        self._save()


class VectorizeHindsightBackend:
    """Adapter for Vectorize Hindsight (Docker :8888, Hindsight Cloud, or hindsight-client SDK)
    paired with a local persistent structured index for deterministic FixScore computation.
    """

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        bank_id: str = "modulas-ai-prod",
        persist_path: str | Path | None = "data/modulas_memory.json",
        timeout_sec: float = 8.0,
    ) -> None:
        self._base_url = (base_url or os.getenv("HINDSIGHT_API_URL") or "").rstrip("/")
        self._api_key = api_key or os.getenv("HINDSIGHT_API_KEY")
        self._bank_id = bank_id
        self._timeout_sec = timeout_sec
        self._local = LocalHindsightBackend(bank_id=bank_id, persist_path=persist_path)
        self._sdk_client: Any = None
        self._remote_healthy: bool = False

        if self._base_url:
            try:
                from hindsight_client import Hindsight  # type: ignore[import-not-found]

                self._sdk_client = Hindsight(base_url=self._base_url, api_key=self._api_key)
                self._remote_healthy = True
            except Exception:
                self._remote_healthy = bool(self._base_url)

    @property
    def backend_name(self) -> str:
        if self._sdk_client is not None:
            return f"vectorize-hindsight-sdk ({self._base_url})"
        if self._base_url:
            return f"vectorize-hindsight-rest ({self._base_url})"
        return self._local.backend_name

    @property
    def bank_id(self) -> str:
        return self._bank_id

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def retain(self, incident: Incident) -> None:
        """Retain into local structured index AND Vectorize Hindsight bank (document_id upsert)."""
        self._local.retain(incident)
        if not self._base_url:
            return

        content = incident_to_memory_text(incident)
        tags = incident_tags(incident)

        if self._sdk_client is not None:
            try:
                self._sdk_client.retain(
                    bank_id=self._bank_id,
                    content=content,
                    document_id=incident.id,
                    metadata={"tags": tags, "service": incident.service, "archetype": incident.archetype},
                )
                return
            except Exception:
                pass

        try:
            import httpx

            url = f"{self._base_url}/v1/default/banks/{self._bank_id}/memories"
            payload = {
                "items": [
                    {
                        "content": content,
                        "document_id": incident.id,
                        "timestamp": incident.timestamp.isoformat(),
                        "tags": tags,
                        "context": f"Production incident on {incident.service}: {incident.alert_signature}",
                    }
                ]
            }
            with httpx.Client(timeout=self._timeout_sec) as client:
                client.post(url, json=payload, headers=self._headers())
        except Exception:
            # Local persistent store guarantees continuity if remote Hindsight is offline
            pass

    def recall(self, query: str, tags: list[str] | None = None, limit: int = 10) -> list[str]:
        if self._sdk_client is not None:
            try:
                res = self._sdk_client.recall(bank_id=self._bank_id, query=query)
                results = getattr(res, "results", None) or []
                texts = [str(getattr(r, "text", r)) for r in results[:limit]]
                if texts:
                    return texts
            except Exception:
                pass

        if self._base_url:
            try:
                import httpx

                url = f"{self._base_url}/v1/default/banks/{self._bank_id}/memories/recall"
                body: dict[str, Any] = {"query": query}
                if tags:
                    body["tags"] = tags
                with httpx.Client(timeout=self._timeout_sec) as client:
                    resp = client.post(url, json=body, headers=self._headers())
                    if resp.status_code == 200:
                        data = resp.json()
                        items = data.get("results", [])
                        if items:
                            return [str(item.get("text", item)) for item in items[:limit]]
            except Exception:
                pass

        return self._local.recall(query=query, tags=tags, limit=limit)

    def reflect(self, query: str, mission: str | None = None) -> str | None:
        if self._sdk_client is not None:
            try:
                res = self._sdk_client.reflect(bank_id=self._bank_id, query=query)
                text = getattr(res, "text", None) or (res if isinstance(res, str) else None)
                if isinstance(text, str) and text.strip():
                    return text.strip()
            except Exception:
                pass

        if self._base_url:
            try:
                import httpx

                url = f"{self._base_url}/v1/default/banks/{self._bank_id}/reflect"
                body: dict[str, Any] = {"query": query}
                if mission:
                    body["context"] = mission
                with httpx.Client(timeout=self._timeout_sec) as client:
                    resp = client.post(url, json=body, headers=self._headers())
                    if resp.status_code == 200:
                        data = resp.json()
                        text = data.get("text") or data.get("response")
                        if isinstance(text, str) and text.strip():
                            return text.strip()
            except Exception:
                pass

        return self._local.reflect(query=query, mission=mission)

    def list_incidents(self) -> list[Incident]:
        return self._local.list_incidents()

    def get_incident(self, incident_id: str) -> Incident | None:
        return self._local.get_incident(incident_id)

    def get_tags(self, incident_id: str) -> list[str]:
        return self._local.get_tags(incident_id)

    def delete(self, incident_id: str) -> bool:
        return self._local.delete(incident_id)

    def clear(self) -> None:
        self._local.clear()


def build_memory_backend(
    bank_id: str | None = None,
    persist_path: str | Path | None = None,
) -> MemoryBackend:
    """Create a Hindsight MemoryBackend from environment configuration or local fallback."""
    resolved_bank = bank_id or os.getenv("HINDSIGHT_BANK_ID") or "modulas-ai-prod"
    api_url = os.getenv("HINDSIGHT_API_URL")
    api_key = os.getenv("HINDSIGHT_API_KEY")

    if api_url or api_key:
        effective_url = api_url or "https://api.hindsight.vectorize.io"
        return VectorizeHindsightBackend(
            base_url=effective_url,
            api_key=api_key,
            bank_id=resolved_bank,
            persist_path=persist_path,
        )

    return LocalHindsightBackend(bank_id=resolved_bank, persist_path=persist_path)
