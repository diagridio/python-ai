# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Reusable Dapr state store client for agent memory persistence."""

import json
import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

_DEFAULT_STORE_NAME = "agent-memory"


class DaprStateStore:
    """Reusable Dapr state store client for agent memory persistence.

    Wraps the Dapr state management API with JSON serialization and
    lazy client initialization.

    Args:
        store_name: Dapr state store component name.
        consistency: Consistency level ("strong" or "eventual").

    Example:
        ```python
        from diagrid.agent.core.state import DaprStateStore

        store = DaprStateStore(store_name="agent-memory")
        store.save("my-key", {"messages": ["hello"]})
        data = store.get("my-key")
        store.delete("my-key")
        store.close()
        ```
    """

    def __init__(
        self,
        store_name: str = _DEFAULT_STORE_NAME,
        consistency: str = "strong",
    ) -> None:
        self._store_name = store_name
        self._consistency = consistency
        self._client: Any = None

    @property
    def store_name(self) -> str:
        """The Dapr state store component name."""
        return self._store_name

    def _get_client(self) -> Any:
        """Lazily create and return the DaprClient."""
        if self._client is None:
            from dapr.clients import DaprClient

            self._client = DaprClient()
        return self._client

    def save(
        self,
        key: str,
        value: Any,
        metadata: Optional[dict[str, str]] = None,
    ) -> None:
        """Save a value to the state store.

        Args:
            key: The state key.
            value: The value to store (will be JSON-serialized).
            metadata: Optional Dapr state metadata.
        """
        client = self._get_client()
        data = json.dumps(value)
        client.save_state(
            store_name=self._store_name,
            key=key,
            value=data,
            state_metadata=metadata,
        )
        logger.debug("Saved state key=%s store=%s", key, self._store_name)

    def get(self, key: str) -> Any | None:
        """Get a value from the state store.

        Args:
            key: The state key.

        Returns:
            The deserialized value, or None if the key does not exist.
        """
        client = self._get_client()
        response = client.get_state(
            store_name=self._store_name,
            key=key,
        )
        if not response.data:
            return None
        return json.loads(response.data.decode())

    def get_with_etag(self, key: str) -> tuple[Any | None, Optional[str]]:
        """A value and its etag (``(None, None)`` when the key does not exist)."""
        response = self._get_client().get_state(store_name=self._store_name, key=key)
        if not response.data:
            return None, None
        return json.loads(response.data.decode()), (response.etag or None)

    def save_with_etag(
        self,
        key: str,
        value: Any,
        etag: Optional[str],
        metadata: Optional[dict[str, str]] = None,
    ) -> bool:
        """Save ``value`` only if the key still has ``etag`` (first-write wins).

        ``etag`` ``None`` asks to save only a key that does not exist yet, but
        Dapr leaves first-write without an etag to each state store: one that
        treats it as an unconditional write lets two concurrent first saves
        of a key both return ``True``. Once the key exists, every save carries
        its etag, which the stores that support etags enforce. Returns
        ``False`` when another write got there first (the sidecar answers
        ``ABORTED``); any other error propagates.
        """
        from dapr.clients.grpc._state import Concurrency, StateOptions

        try:
            self._get_client().save_state(
                store_name=self._store_name,
                key=key,
                value=json.dumps(value),
                etag=etag,
                options=StateOptions(concurrency=Concurrency.first_write),
                state_metadata=metadata,
            )
        except Exception as e:
            if _is_etag_conflict(e):
                logger.debug("Etag conflict on key=%s store=%s", key, self._store_name)
                return False
            raise
        return True

    def delete(self, key: str) -> None:
        """Delete a key from the state store.

        Args:
            key: The state key to delete.
        """
        client = self._get_client()
        client.delete_state(
            store_name=self._store_name,
            key=key,
        )
        logger.debug("Deleted state key=%s store=%s", key, self._store_name)

    def save_bulk(
        self,
        items: list[tuple[str, Any]],
        metadata: Optional[dict[str, str]] = None,
    ) -> None:
        """Save multiple key-value pairs in a single request.

        Args:
            items: List of (key, value) tuples.
            metadata: Optional Dapr state metadata applied to all items.
        """
        client = self._get_client()
        states = []
        for key, value in items:
            from dapr.clients.grpc._state import StateItem

            states.append(
                StateItem(
                    key=key,
                    value=json.dumps(value),
                    metadata=metadata,
                )
            )
        client.save_bulk_state(store_name=self._store_name, states=states)
        logger.debug("Bulk saved %d keys store=%s", len(items), self._store_name)

    def close(self) -> None:
        """Close the underlying DaprClient connection."""
        if self._client is not None:
            self._client.close()
            self._client = None


def _is_etag_conflict(error: Exception) -> bool:
    """Whether a save failed because the key's etag changed (gRPC ``ABORTED``)."""
    code = getattr(error, "code", None)
    if not callable(code):
        return False
    try:
        import grpc

        return bool(code() == grpc.StatusCode.ABORTED)
    except Exception:  # not a gRPC error after all
        return False
