from __future__ import annotations

import re

from waf.core.models import DetectionSignal, FeatureVector, RequestEnvelope
from waf.features.http_v2 import normalize_target
from waf.rules.lifecycle import RuleLifecycleManager

_SQL_BLOCK_COMMENT_RE = re.compile(r"/\*(?:[^*]|\*(?!/)){0,256}\*/", re.S)
_SQL_LINE_COMMENT_RE = re.compile(r"(?:--|#)\s*[^\n]{0,256}")
_INSPECTED_HEADERS = ("user-agent", "referer", "x-forwarded-for", "x-api-version", "x-custom")
MAX_INSPECT_CHARS = 65_536
MAX_HEADER_INSPECT_CHARS = 8_192


class OpenSourceWAFRuleEngine:
    """Deterministic OWASP-aligned signatures plus approved Phase 6 managed rules."""

    name = "open-source-waf-rules"
    RULES = (
        (
            "WAF-SQL-001",
            re.compile(
                r"(?:union\s*(?:all\s*)?select(?:\b|\d|\()|"
                r"(?:'|\"|\b)\s*or\s+(?:'?\d+'?\s*=\s*'?\d+'?|'[^']{1,64}'\s*=\s*'[^']{1,64}')|"
                r";\s*drop\s+table\b|\bdrop\s+table\b|"
                r"\b(?:sleep|benchmark)\s*\(\s*\d+|\bwaitfor\s+delay\b)",
                re.I,
            ),
            "SQL injection signature",
        ),
        (
            "WAF-XSS-001",
            re.compile(
                r"<\s*script\b|javascript\s*:|on(?:error|load|click|mouseover|focus)\s*=|<\s*svg\b[^>]{0,256}on\w+\s*=",
                re.I,
            ),
            "XSS signature",
        ),
        (
            "WAF-TRAV-001",
            re.compile(r"(?:\.\./|\.\.\\|/etc/(?:passwd|shadow)|windows\\win\.ini|/\.git/config)", re.I),
            "path traversal signature",
        ),
        (
            "WAF-CMD-001",
            re.compile(
                r"(?:(?:;|\||&&|\|\|)\s*(?:cat|id|uname|whoami|curl|wget|bash|sh|zsh|nc|ncat|netcat|python|perl|php)\b|"
                r"\$\([^)]{1,128}\)|`(?:cat|id|uname|whoami|ls|curl|wget|bash|sh|nc|python|perl|php)\b[^`]{0,128}`)",
                re.I,
            ),
            "command injection signature",
        ),
        (
            "WAF-SSRF-001",
            re.compile(
                r"(?:169\.254\.169\.254|::ffff:169\.254\.169\.254|metadata\.google\.internal|"
                r"(?:https?|gopher|dict)://(?:127\.0\.0\.1|localhost|0\.0\.0\.0|\[::1\])(?::\d+)?|"
                r"\bfile:///etc/)",
                re.I,
            ),
            "SSRF internal/metadata target signature",
        ),
        (
            "WAF-XXE-001",
            re.compile(r"<!ENTITY\b|<!DOCTYPE\b[^>]{0,256}\bSYSTEM\b", re.I),
            "XXE external entity signature",
        ),
        (
            "WAF-SSTI-001",
            re.compile(
                r"\{\{\s*(?:\d+\s*[\*/+\-]\s*\d+|config\b|self\b|request\b|lipsum\b|__class__|__mro__|__subclasses__)",
                re.I,
            ),
            "SSTI template injection signature",
        ),
        (
            "WAF-JNDI-001",
            re.compile(r"\$\{jndi:(?:ldap|ldaps|rmi|dns|iiop|corba)://", re.I),
            "Log4Shell JNDI injection signature",
        ),
        (
            "WAF-DESER-001",
            re.compile(r"__import__\s*\(|rO0ABX"),
            "unsafe deserialization / code evaluation signature",
        ),
    )

    def __init__(self, rule_lifecycle: RuleLifecycleManager | None = None) -> None:
        self.rule_lifecycle = rule_lifecycle or RuleLifecycleManager()

    @staticmethod
    def _sql_variants(raw_target: str) -> tuple[str, ...]:
        variants = [raw_target]
        if "/*" in raw_target:
            variants.append(_SQL_BLOCK_COMMENT_RE.sub("", raw_target))
            variants.append(_SQL_BLOCK_COMMENT_RE.sub(" ", raw_target))
        if "--" in raw_target or "#" in raw_target:
            variants.append(_SQL_LINE_COMMENT_RE.sub(" ", raw_target))
        return tuple(variants)

    def detect(self, request: RequestEnvelope, features: FeatureVector) -> DetectionSignal:
        header_parts = [
            f"{k}: {str(v)[:MAX_HEADER_INSPECT_CHARS]}"
            for k, v in request.headers.items()
            if str(k).lower() in _INSPECTED_HEADERS and v
        ]
        target_part = normalize_target(request.path, request.query)
        header_block = "\n".join(header_parts)[:MAX_HEADER_INSPECT_CHARS] if header_parts else ""
        body_part = request.body[:MAX_INSPECT_CHARS].decode("utf-8", errors="replace")
        # Place target and inspected headers before body so large bodies cannot push headers out of inspection
        parts = [target_part]
        if header_block:
            parts.append(header_block)
        if body_part:
            parts.append(body_part)
        raw_target = "\n".join(parts)
        sql_haystacks = self._sql_variants(raw_target)
        reasons: list[str] = []
        ids: list[str] = []
        for rid, pat, reason in self.RULES:
            if rid == "WAF-SQL-001":
                if any(pat.search(h) for h in sql_haystacks):
                    ids.append(rid)
                    reasons.append(reason)
            elif pat.search(raw_target):
                ids.append(rid)
                reasons.append(reason)
        for rid in self.rule_lifecycle.match(features):
            ids.append(rid)
            reasons.append(f"managed rule: {self.rule_lifecycle.get(rid).name}")
        matched = bool(ids)
        return DetectionSignal(
            self.name,
            1.0 if matched else 0.0,
            0.99 if matched else 0.10,
            tuple(reasons),
            tuple(dict.fromkeys(ids)),
            {
                "ruleset": "builtin-open-source-waf-v3",
                "feature_schema": features.schema_version,
                "managed_ruleset": self.rule_lifecycle.ruleset_metadata(),
            },
        )
