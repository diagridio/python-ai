# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Unit tests for the shared tool-name sanitizer."""

import re

import pytest

from diagrid.agent.core.tool_names import (
    MAX_TOOL_NAME_LENGTH,
    cap_tool_name,
    sanitize_tool_name,
)

VALID_NAME = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
# How CrewAI names a tool from an MCP server reached through the sidecar:
# the server URL, then the tool.  71 characters once sanitized.
LONG_SERVER = "http-prj0001_7f000001_nip_io_30443_v1_0_diagrid_mcp_my-tools_mcp"
LONG_MCP_NAME = f"{LONG_SERVER}_whoami"
# Pinned so a change to the scheme, which would rename tools that runs
# already in flight call by name, fails here.
LONG_MCP_CAPPED = "http-prj0001_7f000001_nip_io_30443_v1_0_diagrid_mcp_my_95e4803b"
LONG_MCP_OTHER_CAPPED = (
    "http-prj0001_7f000001_nip_io_30443_v1_0_diagrid_mcp_my_52f66f8f"
)


class TestSanitizeToolName:
    def test_long_mcp_name_is_capped(self):
        assert len(LONG_MCP_NAME) > MAX_TOOL_NAME_LENGTH
        capped = sanitize_tool_name(LONG_MCP_NAME)
        assert VALID_NAME.match(capped)
        assert capped == LONG_MCP_CAPPED

    def test_name_at_the_limit_is_unchanged(self):
        name = "a" * MAX_TOOL_NAME_LENGTH
        assert sanitize_tool_name(name) == name

    def test_name_one_over_the_limit_is_capped(self):
        capped = sanitize_tool_name("a" * (MAX_TOOL_NAME_LENGTH + 1))
        assert len(capped) == MAX_TOOL_NAME_LENGTH
        assert re.fullmatch(r"a+_[0-9a-f]{8}", capped)

    def test_long_names_with_a_shared_prefix_stay_distinct(self):
        names = [f"{LONG_SERVER}_whoami", f"{LONG_SERVER}_whereami"]
        capped = [sanitize_tool_name(n) for n in names]
        assert capped == [LONG_MCP_CAPPED, LONG_MCP_OTHER_CAPPED]

    def test_name_is_stable(self):
        assert sanitize_tool_name(LONG_MCP_NAME) == sanitize_tool_name(LONG_MCP_NAME)

    @pytest.mark.parametrize("separator", ["_", "-"])
    def test_cut_drops_a_trailing_separator(self, separator):
        # The cut lands right after the separator, which is dropped.
        capped = sanitize_tool_name("a" * 54 + separator + "b" * 20)
        assert re.fullmatch(r"a{54}_[0-9a-f]{8}", capped)

    def test_cut_drops_a_run_of_trailing_separators(self):
        capped = sanitize_tool_name("a" * 53 + "-_-" + "b" * 20)
        assert re.fullmatch(r"a{53}_[0-9a-f]{8}", capped)

    def test_long_name_of_only_separators_is_still_valid(self):
        capped = sanitize_tool_name("-" * 80)
        assert re.fullmatch(r"_[0-9a-f]{8}", capped)
        assert VALID_NAME.match(capped)

    @pytest.mark.parametrize(
        "name,expected",
        [
            ("get weather", "get_weather"),
            ("a//b", "a_b"),
            ("__x__", "x"),
            ("!!!", "unknown_tool"),
            ("Get-Weather", "Get-Weather"),
        ],
    )
    def test_short_names_keep_their_sanitizing(self, name, expected):
        assert sanitize_tool_name(name) == expected


class TestCapToolName:
    @pytest.mark.parametrize(
        "name", ["get weather", "files.read", "__x__", "a" * MAX_TOOL_NAME_LENGTH]
    )
    def test_name_within_the_limit_is_unchanged(self, name):
        assert cap_tool_name(name) == name

    def test_long_name_is_sanitized(self):
        assert cap_tool_name(LONG_MCP_NAME) == LONG_MCP_CAPPED
