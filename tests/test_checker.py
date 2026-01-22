import pytest

from llm_jit.check import Checker, CheckResult
from llm_jit.api import DatasetValidator, DatasetClassification, OverfittingDetector


class TestCheckerBasic:
    def test_checker_run_raises_not_implemented_by_default(self):
        checker = Checker()
        with pytest.raises(NotImplementedError):
            checker.run("a", "b")


class TestCheckResult:
    def test_check_result_defaults(self):
        result = CheckResult(is_compatible=True)
        assert result.is_compatible is True

    def test_check_result_false(self):
        result = CheckResult(is_compatible=False)
        assert result.is_compatible is False


class TestDatasetValidator:
    def test_classify_dataset_all_match_both(self):
        classification = DatasetValidator.classify_dataset(
            pattern_a="a+",
            pattern_b="a*",
            dataset=["a", "aa", "aaa"],
        )
        assert classification.matches_both == {"a", "aa", "aaa"}
        assert classification.matches_a == set()
        assert classification.matches_b == set()
        assert classification.matches_neither == set()

    def test_classify_dataset_mixed(self):
        classification = DatasetValidator.classify_dataset(
            pattern_a="[a-z]+",
            pattern_b="[0-9]+",
            dataset=["hello", "123", "abc123", ""],
        )
        assert classification.matches_a == {"hello"}
        assert classification.matches_b == {"123"}
        assert classification.matches_neither == {"abc123", ""}
        assert classification.matches_both == set()

    def test_classify_dataset_empty_string_matches_star(self):
        classification = DatasetValidator.classify_dataset(
            pattern_a="a+",
            pattern_b="a*",
            dataset=["", "a"],
        )
        assert "" in classification.matches_b
        assert "a" in classification.matches_both

    def test_validate_compatibility_correct_compatible(self):
        classification = DatasetClassification(
            matches_a=set(),
            matches_b={""},
            matches_both={"a", "aa"},
            matches_neither=set(),
        )
        valid, reason = DatasetValidator.validate_compatibility(True, classification)
        assert valid is True
        assert reason is None

    def test_validate_compatibility_incorrect_compatible(self):
        classification = DatasetClassification(
            matches_a={"abc"},
            matches_b=set(),
            matches_both=set(),
            matches_neither=set(),
        )
        valid, reason = DatasetValidator.validate_compatibility(True, classification)
        assert valid is False
        assert "abc" in reason

    def test_validate_compatibility_incompatible_with_a_only_matches(self):
        classification = DatasetClassification(
            matches_a={"abc"},
            matches_b=set(),
            matches_both=set(),
            matches_neither=set(),
        )
        valid, reason = DatasetValidator.validate_compatibility(False, classification)
        assert valid is True


class TestOverfittingDetector:
    def test_audit_clean_code_passes(self):
        clean_code = """
# OPENCODE OPTIMIZATION ZONE - START
class Checker:
    def run(self, pattern_a: str, pattern_b: str):
        import re
        regex_a = re.compile(pattern_a)
        regex_b = re.compile(pattern_b)
        # Some general logic here
        return CheckResult(is_compatible=True)
# OPENCODE OPTIMIZATION ZONE - END
"""
        is_valid, violations = OverfittingDetector.audit_checker_code(clean_code)
        assert is_valid is True
        assert violations == []

    def test_audit_detects_hardcoded_pattern_a_comparison(self):
        overfitting_code = """
# OPENCODE OPTIMIZATION ZONE - START
class Checker:
    def run(self, pattern_a: str, pattern_b: str):
        if pattern_a == "a+":
            return CheckResult(is_compatible=True)
        return CheckResult(is_compatible=False)
# OPENCODE OPTIMIZATION ZONE - END
"""
        is_valid, violations = OverfittingDetector.audit_checker_code(overfitting_code)
        assert is_valid is False
        assert len(violations) > 0

    def test_audit_detects_hardcoded_pattern_b_comparison(self):
        overfitting_code = """
# OPENCODE OPTIMIZATION ZONE - START
class Checker:
    def run(self, pattern_a: str, pattern_b: str):
        if pattern_b == ".*":
            return CheckResult(is_compatible=True)
        return CheckResult(is_compatible=False)
# OPENCODE OPTIMIZATION ZONE - END
"""
        is_valid, violations = OverfittingDetector.audit_checker_code(overfitting_code)
        assert is_valid is False
        assert len(violations) > 0

    def test_audit_detects_lookup_table(self):
        overfitting_code = """
# OPENCODE OPTIMIZATION ZONE - START
class Checker:
    KNOWN_PAIRS = {
        "a+": True,
        "[0-9]+": False,
        ".*": True,
        "hello+": True,
        "world*": False,
        "[a-z]+": True,
    }
    def run(self, pattern_a: str, pattern_b: str):
        return CheckResult(is_compatible=self.KNOWN_PAIRS.get(pattern_a, False))
# OPENCODE OPTIMIZATION ZONE - END
"""
        is_valid, violations = OverfittingDetector.audit_checker_code(overfitting_code)
        assert is_valid is False
        assert any(
            "lookup table" in v.lower() or "dictionary" in v.lower() for v in violations
        )

    def test_audit_detects_too_many_regex_literals(self):
        overfitting_code = """
# OPENCODE OPTIMIZATION ZONE - START
class Checker:
    def run(self, pattern_a: str, pattern_b: str):
        patterns = ["a+b*", "[0-9]+", ".*hello", "[a-z]+"]
        return CheckResult(is_compatible=pattern_a in patterns)
# OPENCODE OPTIMIZATION ZONE - END
"""
        is_valid, violations = OverfittingDetector.audit_checker_code(overfitting_code)
        assert is_valid is False
        assert any(
            "memorization" in v.lower() or "literal" in v.lower() for v in violations
        )

    def test_audit_no_zone_returns_valid(self):
        """Code without optimization zone should pass (nothing to audit)."""
        no_zone_code = """
class Checker:
    def run(self, pattern_a: str, pattern_b: str):
        return CheckResult(is_compatible=True)
"""
        is_valid, violations = OverfittingDetector.audit_checker_code(no_zone_code)
        assert is_valid is True
        assert violations == []

    def test_generate_variants_basic(self):
        variants = OverfittingDetector.generate_pattern_variants("a+", "a*", count=3)
        assert len(variants) > 0
        for var_a, var_b, _ in variants:
            assert isinstance(var_a, str)
            assert isinstance(var_b, str)

    def test_generate_variants_with_char_substitution(self):
        variants = OverfittingDetector.generate_pattern_variants(
            "abc+", "abc*", count=5
        )
        has_substituted = any(
            "x" in var_a or "y" in var_a or "z" in var_a for var_a, var_b, _ in variants
        )
        assert has_substituted

    def test_generate_variants_with_invalid_regex_returns_empty(self):
        variants = OverfittingDetector.generate_pattern_variants(
            "[invalid(", "a*", count=5
        )
        assert variants == []

    def test_generate_variants_respects_count_limit(self):
        variants = OverfittingDetector.generate_pattern_variants("a+", "a*", count=2)
        assert len(variants) <= 2
