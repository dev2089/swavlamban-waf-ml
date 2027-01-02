"""Unit tests for OWASP CRS v4.30+ smuggling, dotfile, and upload-bypass guard."""
from __future__ import annotations

from waf.detection.crs_v430_guard import CRSV430Guard, is_json_content_type


def test_blocks_sensitive_dotfiles_and_ai_config_paths():
    guard = CRSV430Guard()
    for path in (
        "/.env",
        "/.env.production",
        "/.git/config",
        "/.claude/settings.json",
        "/.cursor/mcp.json",
        "/.ssh/id_rsa",
        "/.aws/credentials",
        "/app/%2eenv",
    ):
        res = guard.inspect(path)
        assert res.blocked is True, f"expected block for {path}"
        assert "CRS430-DOTFILE-001" in res.rule_ids


def test_blocks_trailing_dot_slash_executable_upload_bypasses():
    guard = CRSV430Guard()
    for path in ("/uploads/shell.php/", "/uploads/shell.php.", "/uploads/evil.jsp/.", "/static/run.aspx "):
        res = guard.inspect(path)
        assert res.blocked is True, f"expected block for {path}"
        assert "CRS430-UPLOAD-001" in res.rule_ids


def test_blocks_duplicate_charset_parameter_smuggling():
    guard = CRSV430Guard()
    res = guard.inspect("/search", query="_charset_=utf-8&q=hello&_charset_=iso-8859-1")
    assert res.blocked is True
    assert "CRS430-CHARSET-001" in res.rule_ids

    # Single _charset_ is allowed
    assert guard.inspect("/search", query="_charset_=utf-8&q=hello").blocked is False


def test_allows_benign_routes_and_matches_plus_json_media_types():
    guard = CRSV430Guard()
    assert guard.inspect("/api/v1/products", query="page=1&sort=asc").blocked is False
    assert is_json_content_type({"Content-Type": "application/problem+json; charset=utf-8"}) is True
    assert is_json_content_type({"content-type": "application/vnd.api+json"}) is True
    assert is_json_content_type({"Content-Type": "text/plain"}) is False
