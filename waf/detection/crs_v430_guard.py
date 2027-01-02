"""OWASP CRS v4.30+ parity guard: multi-charset smuggling, upload suffix bypasses, and dotfiles.

Zero-dependency inline detector covering:
- Duplicate ``_charset_`` parameter smuggling across query strings and form bodies.
- Trailing dot/slash executable upload bypasses (e.g. ``shell.php/``, ``shell.php.``, ``evil.jsp/.``).
- Sensitive configuration, VCS, and AI-agent dotfiles (``.env``, ``.git/config``, ``.claude``,
  ``.cursor``, ``.ssh/``, ``.aws/credentials``, ``.htaccess``, ``wp-config.php``).
- Structured ``application/*+json`` media-type detection helper.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Mapping
from urllib.parse import parse_qsl, unquote

_SENSITIVE_DOTFILE_RE = re.compile(
    r"(?i)(?:^|/)(?:"
    r"\.env(?:\.[a-z0-9_-]+)?|"
    r"\.git(?:/|$)|"
    r"\.claude(?:/|$)|"
    r"\.cursor(?:/|$)|"
    r"\.codex(?:/|$)|"
    r"\.ssh(?:/|$)|"
    r"\.aws(?:/|$)|"
    r"\.htaccess$|"
    r"\.htpasswd$|"
    r"\.npmrc$|"
    r"\.pypirc$|"
    r"wp-config\.php$|"
    r"docker-compose\.ya?ml$"
    r")"
)

_TRAILING_BYPASS_RE = re.compile(
    r"(?i)\.(?:php[3457]?|phtml|phar|jsp|jspx|asp|aspx|cgi|pl|py|sh|exe)(?:[./\\ ]+|%20|%2e)+$"
)

_JSON_MEDIA_TYPE_RE = re.compile(r"(?i)^\s*application/(?:[a-z0-9.+-]+\+)?json(?:\s*;|$)")


def is_json_content_type(headers: Mapping[str, str]) -> bool:
    """Return True for ``application/json`` and any ``application/*+json`` subtype."""
    for k, v in headers.items():
        if k.lower() == "content-type":
            return bool(_JSON_MEDIA_TYPE_RE.match(v or ""))
    return False


@dataclass(frozen=True)
class CRS430Result:
    decision: str  # "allow" | "block"
    blocked: bool
    risk_score: float
    rule_ids: tuple[str, ...]
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "blocked": self.blocked,
            "risk_score": round(self.risk_score, 3),
            "rule_ids": list(self.rule_ids),
            "reasons": list(self.reasons),
        }


class CRSV430Guard:
    """Inline detector for CRS v4.30+ smuggling, dotfile, and upload-bypass vectors."""

    def inspect(
        self,
        path: str,
        query: str = "",
        headers: Mapping[str, str] | None = None,
        body: bytes | str = "",
    ) -> CRS430Result:
        rule_ids: list[str] = []
        reasons: list[str] = []

        decoded_path = unquote(path or "")
        # Double-decode once for encoded dotfile/suffix evasion (%252e)
        decoded_twice = unquote(decoded_path)

        if _SENSITIVE_DOTFILE_RE.search(decoded_path) or _SENSITIVE_DOTFILE_RE.search(decoded_twice):
            rule_ids.append("CRS430-DOTFILE-001")
            reasons.append("Attempt to access sensitive config, VCS, or AI-agent dotfile")

        if _TRAILING_BYPASS_RE.search(decoded_path) or _TRAILING_BYPASS_RE.search(decoded_twice):
            rule_ids.append("CRS430-UPLOAD-001")
            reasons.append("Executable extension trailing dot/slash/space bypass detected")

        # Duplicate _charset_ parameter smuggling in query string or form body.
        charset_count = 0
        if query:
            for k, _ in parse_qsl(query, keep_blank_values=True):
                if k.lower() == "_charset_":
                    charset_count += 1
        if body:
            body_text = body.decode("utf-8", errors="ignore") if isinstance(body, (bytes, bytearray)) else body
            if "_charset_" in body_text.lower() and not (headers and is_json_content_type(headers)):
                for k, _ in parse_qsl(body_text, keep_blank_values=True):
                    if k.lower() == "_charset_":
                        charset_count += 1
        if charset_count > 1:
            rule_ids.append("CRS430-CHARSET-001")
            reasons.append("Duplicate _charset_ parameter smuggling detected")

        if not rule_ids:
            return CRS430Result("allow", False, 0.0, (), ())

        risk = 0.94 if len(rule_ids) == 1 else min(0.99, 0.94 + 0.03 * (len(rule_ids) - 1))
        return CRS430Result(
            decision="block",
            blocked=True,
            risk_score=risk,
            rule_ids=tuple(rule_ids),
            reasons=tuple(reasons),
        )
