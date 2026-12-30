"""Unit and integration tests for WAF-as-Code PolicyRiskLinter and SARIF 2.1.0 export."""
from __future__ import annotations

import json

from waf.rules import PolicyRiskLinter, RuleRecord, SARIF_SCHEMA_URL, SARIF_VERSION


def test_builtin_waf_rules_pass_linter_with_zero_errors() -> None:
    linter = PolicyRiskLinter()
    report = linter.lint_builtin_engine()
    assert report.rules_checked >= 9
    assert report.passed is True
    assert report.error_count == 0


def test_linter_detects_redos_nested_quantifier_and_invalid_regex() -> None:
    linter = PolicyRiskLinter()
    report = linter.lint_regex_rules(
        [
            {"rule_id": "CUSTOM-REDOS-1", "pattern": r"(a+)+$", "action": "block", "description": "Bad regex"},
            {"rule_id": "CUSTOM-BAD-2", "pattern": r"[unclosed", "action": "block", "description": "Syntax error"},
        ]
    )
    assert report.passed is False
    codes = {f.code for f in report.findings}
    assert "WAF-LINT-002" in codes
    assert "WAF-LINT-001" in codes
    assert report.error_count == 2


def test_linter_flags_overly_broad_allowlist_and_duplicates() -> None:
    linter = PolicyRiskLinter()
    report = linter.lint_regex_rules(
        [
            {"rule_id": "ALLOW-ALL", "pattern": ".*", "action": "allow", "description": "Dangerous allow"},
            {"rule_id": "DUP-1", "pattern": r"foo\d+", "action": "block", "description": "First"},
            {"rule_id": "DUP-1", "pattern": r"bar\d+", "action": "block", "description": "Same ID"},
            {"rule_id": "DUP-2", "pattern": r"foo\d+", "action": "block", "description": "Same pattern"},
        ]
    )
    codes = [f.code for f in report.findings]
    assert "WAF-LINT-005" in codes
    assert "WAF-LINT-004" in codes
    assert "WAF-LINT-006" in codes
    assert report.passed is False


def test_linter_warns_on_multiple_unbounded_wildcards_and_missing_description() -> None:
    linter = PolicyRiskLinter()
    report = linter.lint_regex_rules(
        [
            {"rule_id": "SLOW-1", "pattern": r"select.*from.*where", "action": "block"},
        ]
    )
    codes = {f.code for f in report.findings}
    assert "WAF-LINT-003" in codes
    assert "WAF-LINT-008" in codes
    assert report.passed is True


def test_linter_validates_managed_rule_records() -> None:
    linter = PolicyRiskLinter()
    bad_rule = RuleRecord(
        rule_id="INVALID-ID",
        name="Weak rule",
        description="Below confidence floor",
        matcher_type="feature_threshold",
        matcher={"feature": "has_sql_keyword", "operator": ">=", "threshold": 1.0},
        action="block",
        confidence=0.40,
        source="phase5-decision-evidence",
        source_request_id="req-1",
        source_detector="ml",
    )
    report = linter.lint_managed_rules([bad_rule])
    assert report.passed is False
    assert any(f.code == "WAF-LINT-007" for f in report.findings)


def test_sarif_2_1_0_export_structure_and_json_roundtrip() -> None:
    linter = PolicyRiskLinter()
    report = linter.lint_regex_rules(
        [
            {"rule_id": "CUSTOM-REDOS-1", "pattern": r"(a+)+$", "action": "block", "description": "Nested"},
        ],
        source="rules/custom.json",
    )
    sarif = report.to_sarif()
    assert sarif["$schema"] == SARIF_SCHEMA_URL
    assert sarif["version"] == SARIF_VERSION
    assert len(sarif["runs"]) == 1
    run = sarif["runs"][0]
    assert run["tool"]["driver"]["name"] == "swavlamban-waf-policy-linter"
    assert len(run["results"]) == 1
    result = run["results"][0]
    assert result["ruleId"] == "WAF-LINT-002"
    assert result["level"] == "error"
    assert result["locations"][0]["physicalLocation"]["artifactLocation"]["uri"] == "rules/custom.json"
    raw = json.dumps(sarif)
    assert "WAF-LINT-002" in raw
