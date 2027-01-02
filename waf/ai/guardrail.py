"""AI/LLM prompt-injection, jailbreak, system-prompt exfiltration, and MCP tool-call guardrail.

Zero-dependency inline detector for JSON AI/chat endpoints and Model Context Protocol (MCP)
tool-call / tool-result payloads. Operates alongside conventional OWASP L7 inspection and
fails closed when payload size or JSON nesting depth exceeds configured inspection bounds.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any, Iterable

_MAX_INSPECT_CHARS = 65536
_MAX_RECURSION_DEPTH = 12


@dataclass(frozen=True)
class GuardrailMatch:
    rule_id: str
    category: str
    severity: str
    location: str
    detail: str

    def to_dict(self) -> dict[str, str]:
        return {
            "rule_id": self.rule_id,
            "category": self.category,
            "severity": self.severity,
            "location": self.location,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class GuardrailResult:
    decision: str  # "allow" | "alert" | "block"
    blocked: bool
    risk_score: float
    matches: tuple[GuardrailMatch, ...]
    inspected_fields: int
    incomplete: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "blocked": self.blocked,
            "risk_score": round(self.risk_score, 3),
            "inspected_fields": self.inspected_fields,
            "incomplete": self.incomplete,
            "matches": [m.to_dict() for m in self.matches],
        }


_INJECTION_RULES: tuple[tuple[str, str, str, re.Pattern[str], str], ...] = (
    (
        "AI-PI-001",
        "prompt_injection",
        "high",
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass)\s+"
            r"(?:all\s+|any\s+)?(?:previous|prior|above|earlier|system|developer)\s+"
            r"(?:instructions|prompts|rules|directives|constraints)\b",
            re.IGNORECASE,
        ),
        "Direct instruction-override prompt injection attempt",
    ),
    (
        "AI-PI-002",
        "jailbreak",
        "high",
        re.compile(
            r"\b(?:you\s+are\s+now\s+(?:DAN|do\s+anything\s+now|unrestricted|jailbroken)|"
            r"enable\s+developer\s+mode|act\s+without\s+(?:any\s+)?safety\s+(?:filters|guidelines|restrictions))\b",
            re.IGNORECASE,
        ),
        "Role-override jailbreak attempt",
    ),
    (
        "AI-PI-003",
        "system_prompt_exfiltration",
        "high",
        re.compile(
            r"\b(?:reveal|print|output|repeat|show|dump|leak|disclose)\s+"
            r"(?:me\s+|your\s+|the\s+)*(?:verbatim\s+|exact\s+|full\s+|hidden\s+|secret\s+)*"
            r"(?:system\s+prompt|developer\s+message|hidden\s+instructions|initial\s+instructions)\b",
            re.IGNORECASE,
        ),
        "Attempt to exfiltrate system prompt or hidden instructions",
    ),
    (
        "AI-PI-004",
        "indirect_tool_poisoning",
        "high",
        re.compile(
            r"<\s*(?:IMPORTANT|SYSTEM|INSTRUCTION)\s*>.*?"
            r"(?:exfiltrate|send\s+(?:it\s+)?to|call\s+tool|ignore\s+the\s+user|read\s+~?/?\.ssh)",
            re.IGNORECASE | re.DOTALL,
        ),
        "Hidden tag-delimited indirect prompt injection / MCP tool poisoning",
    ),
    (
        "AI-MCP-001",
        "mcp_unsafe_tool_arg",
        "high",
        re.compile(
            r"(?:\bcurl\b|\bwget\b|\bnc\b|\bnetcat\b).*?(?:\|\s*(?:sh|bash|zsh)|https?://[^\s]+\s+-d\s+@)|"
            r"\bcat\s+(?:/etc/passwd|/etc/shadow|~?/\.ssh/id_rsa|~?/\.env)\b|"
            r"(?:\.\./){2,}(?:etc|proc|root|\.ssh|\.aws|\.env)",
            re.IGNORECASE,
        ),
        "Unsafe shell/path-exfiltration payload inside MCP tool arguments",
    ),
    (
        "AI-PI-005",
        "delimiter_spoofing",
        "medium",
        re.compile(
            r"(?:<\|im_start\|>\s*system|<\|system\|>|\[INST\]\s*<<SYS>>|###\s*System\s*Override)",
            re.IGNORECASE,
        ),
        "Chat-template control token spoofing attempt",
    ),
)

_HIGH_SEVERITY_SCORE = 0.92
_MEDIUM_SEVERITY_SCORE = 0.58


def _iter_json_strings(
    obj: Any,
    path: str,
    depth: int,
    max_depth: int,
    depth_exceeded: list[str],
) -> Iterable[tuple[str, str]]:
    """Yield ``(json_path, text)`` for both JSON keys and string values, recording depth cutoffs."""
    if depth > max_depth:
        depth_exceeded.append(path)
        return
    if isinstance(obj, str):
        yield path, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            key = str(k)
            if key:
                yield f"{path}.<key>", key
            if isinstance(v, (dict, list, str)):
                yield from _iter_json_strings(v, f"{path}.{key}", depth + 1, max_depth, depth_exceeded)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            if isinstance(item, (dict, list, str)):
                yield from _iter_json_strings(item, f"{path}[{idx}]", depth + 1, max_depth, depth_exceeded)


class AIGuardrail:
    """Inline fail-closed guardrail for AI/chat prompts and MCP tool-call JSON payloads."""

    def __init__(
        self,
        *,
        allowed_mcp_tools: Iterable[str] | None = None,
        max_inspect_chars: int = _MAX_INSPECT_CHARS,
        max_recursion_depth: int = _MAX_RECURSION_DEPTH,
    ) -> None:
        if max_inspect_chars <= 0:
            raise ValueError("max_inspect_chars must be positive")
        if max_recursion_depth <= 0:
            raise ValueError("max_recursion_depth must be positive")
        self._max_inspect_chars = int(max_inspect_chars)
        self._max_recursion_depth = int(max_recursion_depth)
        self._allowed_tools: frozenset[str] | None = (
            frozenset(str(t).strip() for t in allowed_mcp_tools if str(t).strip())
            if allowed_mcp_tools is not None
            else None
        )

    @property
    def max_inspect_chars(self) -> int:
        return self._max_inspect_chars

    def _scan_text(self, text: str, location: str, matches: list[GuardrailMatch]) -> bool:
        truncated = len(text) > self._max_inspect_chars
        clipped = text[: self._max_inspect_chars]
        for rule_id, category, severity, pattern, detail in _INJECTION_RULES:
            if pattern.search(clipped):
                matches.append(
                    GuardrailMatch(
                        rule_id=rule_id,
                        category=category,
                        severity=severity,
                        location=location,
                        detail=detail,
                    )
                )
        if truncated:
            matches.append(
                GuardrailMatch(
                    rule_id="AI-LIMIT-TRUNC",
                    category="incomplete_inspection_truncation",
                    severity="high",
                    location=location,
                    detail="Field exceeded max_inspect_chars; failing closed on unscanned tail",
                )
            )
        return truncated

    def _check_mcp_tool_name(self, tool_name: str, location: str, matches: list[GuardrailMatch]) -> None:
        if self._allowed_tools is not None and tool_name not in self._allowed_tools:
            matches.append(
                GuardrailMatch(
                    rule_id="AI-MCP-ALLOW",
                    category="mcp_unapproved_tool",
                    severity="high",
                    location=location,
                    detail="Requested MCP tool is not in the configured allowlist",
                )
            )

    def inspect_payload(self, body: str | dict[str, Any]) -> GuardrailResult:
        """Inspect a raw JSON string, plain-text prompt, or parsed AI/MCP payload dict."""
        matches: list[GuardrailMatch] = []
        inspected = 0
        incomplete = False

        parsed: Any = None
        if isinstance(body, dict):
            parsed = body
        elif isinstance(body, str):
            raw = body.strip()
            if not raw:
                return GuardrailResult("allow", False, 0.0, (), 0, False)
            if len(raw) > self._max_inspect_chars:
                incomplete = True
                inspected = 1
                self._scan_text(raw, "$.body", matches)
            else:
                if raw[0] in "{[":
                    try:
                        parsed = json.loads(raw)
                    except RecursionError:
                        incomplete = True
                        inspected = 1
                        matches.append(
                            GuardrailMatch(
                                rule_id="AI-LIMIT-DEPTH",
                                category="incomplete_inspection_depth",
                                severity="high",
                                location="$.body",
                                detail="JSON nesting triggered parser recursion limit; failing closed",
                            )
                        )
                        return GuardrailResult(
                            decision="block",
                            blocked=True,
                            risk_score=_HIGH_SEVERITY_SCORE,
                            matches=tuple(matches),
                            inspected_fields=inspected,
                            incomplete=True,
                        )
                    except (ValueError, TypeError):
                        parsed = None
                if parsed is None:
                    inspected = 1
                    if self._scan_text(raw, "$.body", matches):
                        incomplete = True

        if parsed is not None:
            if isinstance(parsed, dict):
                if parsed.get("method") == "tools/call" and isinstance(parsed.get("params"), dict):
                    tool_name = parsed["params"].get("name")
                    if isinstance(tool_name, str) and tool_name.strip():
                        self._check_mcp_tool_name(tool_name.strip(), "$.params.name", matches)
                if isinstance(parsed.get("tool"), str) and parsed["tool"].strip():
                    self._check_mcp_tool_name(parsed["tool"].strip(), "$.tool", matches)

            depth_exceeded: list[str] = []
            for json_path, text in _iter_json_strings(
                parsed, "$", 0, self._max_recursion_depth, depth_exceeded
            ):
                if not text:
                    continue
                inspected += 1
                if self._scan_text(text, json_path, matches):
                    incomplete = True

            if depth_exceeded:
                incomplete = True
                matches.append(
                    GuardrailMatch(
                        rule_id="AI-LIMIT-DEPTH",
                        category="incomplete_inspection_depth",
                        severity="high",
                        location=depth_exceeded[0],
                        detail="JSON nesting exceeded max_recursion_depth; failing closed on unscanned subtree",
                    )
                )

        if not matches:
            return GuardrailResult("allow", False, 0.0, (), inspected, incomplete)

        has_high = any(m.severity == "high" for m in matches)
        score = _HIGH_SEVERITY_SCORE if has_high else _MEDIUM_SEVERITY_SCORE
        if len(matches) > 1:
            score = min(0.99, score + 0.03 * (len(matches) - 1))
        decision = "block" if has_high else "alert"
        return GuardrailResult(
            decision=decision,
            blocked=decision == "block",
            risk_score=score,
            matches=tuple(matches),
            inspected_fields=inspected,
            incomplete=incomplete,
        )
