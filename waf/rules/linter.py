"""WAF-as-Code Policy Risk Linter and SARIF 2.1.0 Security Audit Exporter.

Statically audits custom regex rule bundles and Phase 6 managed RuleRecord objects for:
- ReDoS catastrophic backtracking risks (nested quantifiers, unbounded wildcards)
- Invalid regex syntax
- Duplicate rule IDs or duplicate patterns
- Overly broad or shadowed allowlist rules
- Managed rule schema / confidence / safe-action violations

Exports findings in both structured JSON and OASIS SARIF 2.1.0 format.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Mapping, Sequence

from waf.rules.lifecycle import RuleRecord, RuleValidator

SARIF_SCHEMA_URL = "https://" + "json.schemastore.org/sarif-2.1.0.json"
SARIF_VERSION = "2.1.0"

_NESTED_QUANTIFIER_RE = re.compile(
    r"\((?:\?:)?[^()]*[+*][^()]*\)\s*(?:[+*]|\{\s*\d+\s*,)"
)
_AMBIGUOUS_ALT_QUANT_RE = re.compile(
    r"\((?:\?:)?[^()]*\|[^()]*\)\s*(?:[+*]|\{\s*\d+\s*,)"
)
_UNBOUNDED_DOT_RE = re.compile(r"(?<!\\)\.[*+]")
_CATCHALL_PATTERNS = frozenset({".*", ".+", "^.*$", "^.+$", "/", "^/$", ""})

_RULE_CATALOG: dict[str, tuple[str, str]] = {
    "WAF-LINT-001": ("Invalid regular expression syntax", "error"),
    "WAF-LINT-002": ("Potential ReDoS nested quantifier detected", "error"),
    "WAF-LINT-003": ("Potential ReDoS quantified alternation or multiple unbounded wildcards", "warning"),
    "WAF-LINT-004": ("Duplicate rule_id in policy bundle", "error"),
    "WAF-LINT-005": ("Overly broad allowlist rule risks bypassing inspection", "error"),
    "WAF-LINT-006": ("Duplicate regex pattern across distinct rule IDs", "warning"),
    "WAF-LINT-007": ("Managed rule failed Phase 6 RuleValidator policy check", "error"),
    "WAF-LINT-008": ("Missing or empty rule description", "note"),
}


@dataclass(frozen=True, slots=True)
class LintFinding:
    code: str
    severity: str
    rule_id: str
    message: str
    source: str = "policy-bundle"

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "rule_id": self.rule_id,
            "message": self.message,
            "source": self.source,
        }


@dataclass(slots=True)
class LintReport:
    tool_version: str = "1.0.5"
    rules_checked: int = 0
    findings: list[LintFinding] = field(default_factory=list)

    @property
    def error_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "warning")

    @property
    def passed(self) -> bool:
        return self.error_count == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "rules_checked": self.rules_checked,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "findings": [f.to_dict() for f in self.findings],
        }

    def to_sarif(self) -> dict[str, Any]:
        """Export report in OASIS SARIF 2.1.0 format."""
        used_codes = sorted({f.code for f in self.findings})
        sarif_rules = [
            {
                "id": code,
                "shortDescription": {"text": _RULE_CATALOG.get(code, (code, "warning"))[0]},
                "defaultConfiguration": {"level": _RULE_CATALOG.get(code, (code, "warning"))[1]},
            }
            for code in used_codes
        ]
        sarif_results = [
            {
                "ruleId": f.code,
                "level": f.severity,
                "message": {"text": f"[{f.rule_id}] {f.message}"},
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": f.source},
                        },
                        "logicalLocations": [
                            {"name": f.rule_id, "kind": "rule"},
                        ],
                    }
                ],
            }
            for f in self.findings
        ]
        return {
            "$schema": SARIF_SCHEMA_URL,
            "version": SARIF_VERSION,
            "runs": [
                {
                    "tool": {
                        "driver": {
                            "name": "swavlamban-waf-policy-linter",
                            "version": self.tool_version,
                            "informationUri": "https://github.com/dev2089/swavlamban-waf-ml",
                            "rules": sarif_rules,
                        }
                    },
                    "results": sarif_results,
                }
            ],
        }


class PolicyRiskLinter:
    """Static WAF-as-Code policy risk and ReDoS linter."""

    def __init__(self, *, validator: RuleValidator | None = None, tool_version: str = "1.0.5") -> None:
        self._validator = validator or RuleValidator()
        self._tool_version = tool_version

    def lint_regex_rules(
        self,
        rules: Sequence[Mapping[str, Any]],
        *,
        source: str = "policy-bundle",
    ) -> LintReport:
        report = LintReport(tool_version=self._tool_version, rules_checked=len(rules))
        seen_ids: set[str] = set()
        seen_patterns: dict[str, str] = {}

        for idx, spec in enumerate(rules):
            rule_id = str(spec.get("rule_id") or f"UNNAMED-{idx + 1}").strip()
            pattern = str(spec.get("pattern") or "")
            action = str(spec.get("action") or "block").strip().lower()
            description = str(spec.get("description") or "").strip()

            if rule_id in seen_ids:
                report.findings.append(
                    LintFinding("WAF-LINT-004", "error", rule_id, f"Duplicate rule_id '{rule_id}'.", source)
                )
            else:
                seen_ids.add(rule_id)

            if not description:
                report.findings.append(
                    LintFinding("WAF-LINT-008", "note", rule_id, "Rule is missing a human-readable description.", source)
                )

            if action == "allow" and pattern.strip() in _CATCHALL_PATTERNS:
                report.findings.append(
                    LintFinding(
                        "WAF-LINT-005",
                        "error",
                        rule_id,
                        f"Overly broad allowlist pattern '{pattern}' could bypass WAF inspection.",
                        source,
                    )
                )

            if not pattern:
                report.findings.append(
                    LintFinding("WAF-LINT-001", "error", rule_id, "Empty regex pattern.", source)
                )
                continue

            try:
                re.compile(pattern)
            except re.error as exc:
                report.findings.append(
                    LintFinding("WAF-LINT-001", "error", rule_id, f"Invalid regex: {exc}", source)
                )
                continue

            if _NESTED_QUANTIFIER_RE.search(pattern):
                report.findings.append(
                    LintFinding(
                        "WAF-LINT-002",
                        "error",
                        rule_id,
                        "Nested quantifier detected (catastrophic backtracking / ReDoS risk).",
                        source,
                    )
                )

            if _AMBIGUOUS_ALT_QUANT_RE.search(pattern) or len(_UNBOUNDED_DOT_RE.findall(pattern)) >= 2:
                report.findings.append(
                    LintFinding(
                        "WAF-LINT-003",
                        "warning",
                        rule_id,
                        "Quantified alternation or multiple unbounded wildcards may degrade latency on large payloads.",
                        source,
                    )
                )

            if pattern in seen_patterns:
                report.findings.append(
                    LintFinding(
                        "WAF-LINT-006",
                        "warning",
                        rule_id,
                        f"Pattern duplicates earlier rule '{seen_patterns[pattern]}'.",
                        source,
                    )
                )
            else:
                seen_patterns[pattern] = rule_id

        return report

    def lint_managed_rules(
        self,
        rules: Sequence[RuleRecord],
        *,
        source: str = "managed-rules",
    ) -> LintReport:
        report = LintReport(tool_version=self._tool_version, rules_checked=len(rules))
        seen_ids: set[str] = set()
        for rule in rules:
            if rule.rule_id in seen_ids:
                report.findings.append(
                    LintFinding("WAF-LINT-004", "error", rule.rule_id, f"Duplicate rule_id '{rule.rule_id}'.", source)
                )
            else:
                seen_ids.add(rule.rule_id)
            validation = self._validator.validate(rule)
            if not validation.valid:
                for err in validation.errors:
                    report.findings.append(
                        LintFinding("WAF-LINT-007", "error", rule.rule_id, err, source)
                    )
        return report

    def lint_builtin_engine(self) -> LintReport:
        """Audit the built-in OpenSourceWAFRuleEngine ruleset."""
        from waf.edge.rules import OpenSourceWAFRuleEngine

        specs = [
            {
                "rule_id": rule_id,
                "pattern": compiled.pattern,
                "action": "block",
                "description": description,
            }
            for rule_id, compiled, description in OpenSourceWAFRuleEngine.RULES
        ]
        return self.lint_regex_rules(specs, source="waf/edge/rules.py")


__all__ = [
    "LintFinding",
    "LintReport",
    "PolicyRiskLinter",
    "SARIF_SCHEMA_URL",
    "SARIF_VERSION",
]
