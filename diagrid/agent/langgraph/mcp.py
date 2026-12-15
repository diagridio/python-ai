# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Call an MCP server's tools from a LangGraph node, as the run's user.

Node activities run under the run's workflow session.  An MCP connection made
here sends that session to the app's own sidecar, which calls the MCP server
on the user's behalf::

    from diagrid.agent.langgraph.mcp import load_run_tools, sidecar_connection

    connection = sidecar_connection(MCP_URL)

    async def agent(state):
        tools = await load_run_tools(connection)
        ...

The connection is a streamable-HTTP one whose ``httpx_client_factory`` builds
the identity client from :mod:`diagrid.identity.http`.  That client sends the
session only to the sidecar's origin and drops it on a redirect anywhere else.
Passing ``DiagridIdentityAuth`` as the connection's ``auth`` instead would not
do that: an ``auth`` cannot stop headers following a redirect.

List tools inside the node, on every run.  A tool list built under one run's
session is that user's list, so never cache it at module level or share it
between runs.  A sidecar that refuses the session fails the node without
retries, as for any other session call.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

_INSTALL_HINT = (
    "diagrid.agent.langgraph.mcp needs langchain-mcp-adapters and httpx2; "
    'install them with: pip install "diagrid[langgraph,identity]"'
)

try:
    import httpx2
    from langchain_core.tools import BaseTool
    from langchain_mcp_adapters.sessions import StreamableHttpConnection
    from langchain_mcp_adapters.tools import load_mcp_tools

    from diagrid.agent.core.tool_names import sanitize_tool_name
    from diagrid.identity.auth import DiagridIdentityAuth, _drop_off_sidecar
    from diagrid.identity.http import AsyncClient
except ImportError as exc:
    raise ImportError(_INSTALL_HINT) from exc

__all__ = [
    "IdentityClientFactory",
    "load_run_tools",
    "sidecar_connection",
]


class IdentityClientFactory:
    """An ``httpx_client_factory`` that builds the identity client.

    langchain-mcp-adapters calls it once per MCP session.  Each client reads
    the run's session at send time, so one factory serves every run.  Refuses
    an ``auth``: one would replace the identity on every request.  The
    connection's extra ``headers``, such as ``dapr-api-token``, follow the
    same rule as the session: they go only to the sidecar, and are dropped on
    a redirect off the origin first called.
    """

    def __init__(self, sidecar_url: Optional[str] = None) -> None:
        self._sidecar_url = sidecar_url
        self._auth = DiagridIdentityAuth(sidecar_url=sidecar_url)

    def __call__(
        self,
        headers: Optional[Dict[str, str]] = None,
        timeout: Any = None,
        auth: Any = None,
    ) -> httpx2.AsyncClient:
        if auth is not None:
            raise TypeError(
                "an MCP connection to the sidecar takes no auth; the identity "
                "client chooses the credentials"
            )
        hooks = (
            {"request": [_drop_off_sidecar(headers, self._sidecar_url)]}
            if headers
            else None
        )
        return AsyncClient(
            auth=self._auth,
            headers=headers,
            timeout=_as_httpx2_timeout(timeout),
            # Matches the MCP SDK's own default client.  Safe because the
            # identity client drops the session on a hop off the sidecar,
            # and the hook drops the extra headers.
            follow_redirects=True,
            event_hooks=hooks,
        )


def _as_httpx2_timeout(timeout: Any) -> httpx2.Timeout:
    """*timeout* as an ``httpx2.Timeout``.

    langchain-mcp-adapters passes an ``httpx.Timeout``, which httpx2 does not
    accept, so its four values are copied across.
    """
    if timeout is None:
        return httpx2.Timeout(None)
    if isinstance(timeout, (int, float)):
        return httpx2.Timeout(timeout)
    return httpx2.Timeout(
        connect=timeout.connect,
        read=timeout.read,
        write=timeout.write,
        pool=timeout.pool,
    )


def sidecar_connection(
    url: str,
    *,
    sidecar_url: Optional[str] = None,
    headers: Optional[Dict[str, str]] = None,
) -> StreamableHttpConnection:
    """A streamable-HTTP connection to an MCP server behind the sidecar.

    Args:
        url: The MCP endpoint, on the app's own sidecar.
        sidecar_url: The sidecar, when it is not the one the Dapr environment
            names.  The session goes to this origin only.
        headers: Extra headers for every request to the sidecar, such as
            ``dapr-api-token``.  Requests anywhere else go without them.

    The connection holds no credential, so a module-level one is safe to share.
    """
    connection: StreamableHttpConnection = {
        "transport": "streamable_http",
        "url": url,
        # The protocol is annotated with httpx types; the MCP SDK drives the
        # httpx2 client this returns through the same calls.
        "httpx_client_factory": IdentityClientFactory(sidecar_url),  # type: ignore[typeddict-item]
    }
    if headers:
        connection["headers"] = dict(headers)
    return connection


async def load_run_tools(connection: StreamableHttpConnection) -> List[BaseTool]:
    """List the MCP server's tools for the current run, as LangChain tools.

    Call it inside a node, on every run: the list is fetched under the run's
    session, and each tool call opens its own MCP session under whichever
    session is current when it runs.

    A tool name the model would reject, such as one over 64 characters, is
    renamed by :func:`~diagrid.agent.core.tool_names.sanitize_tool_name`.
    Bind the returned tools to the model and hand the same list to the
    ``ToolNode``, so both use that name; each tool still calls the server by
    the server's own name.

    Raises:
        ValueError: Two of the server's tools would get the same name.
    """
    return _with_model_names(await load_mcp_tools(None, connection=connection))


def _with_model_names(tools: List[BaseTool]) -> List[BaseTool]:
    """*tools*, each renamed on a copy where the model would reject its name.

    The adapter's tool calls the server by the MCP tool's own name, which it
    holds apart from ``name``, so the rename reaches only the model and the
    ``ToolNode`` lookup.
    """
    renamed: List[BaseTool] = []
    seen: Dict[str, str] = {}
    for tool in tools:
        model_name = sanitize_tool_name(tool.name)
        if model_name in seen:
            raise ValueError(
                f"MCP tools {seen[model_name]!r} and {tool.name!r} would both be "
                f"named {model_name!r}"
            )
        seen[model_name] = tool.name
        renamed.append(
            tool
            if model_name == tool.name
            else tool.model_copy(update={"name": model_name})
        )
    return renamed
