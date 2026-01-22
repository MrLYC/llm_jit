import pytest

from llm_jit.check import Checker, CheckResult
from llm_jit.api import DatasetValidator, DatasetClassification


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
