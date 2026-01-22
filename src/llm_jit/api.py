#!/usr/bin/env python3
import ast
import json
import os
import random
import re
import string
import subprocess
import sys
import threading
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional

from flask import Flask, jsonify, request
from opencode_ai import Opencode

CHECK_SCRIPT_PATH = Path(__file__).parent / "check.py"
PROJECT_ROOT = Path(__file__).parent.parent.parent

RANDOM_VERIFICATION_PROBABILITY = 0.1
GENERALIZATION_TEST_COUNT = 5
MODEL_ID = os.environ.get("OPENCODE_MODEL_ID", "claude-sonnet-4-20250514")
PROVIDER_ID = os.environ.get("OPENCODE_PROVIDER_ID", "anthropic")


class TaskStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class ResultSource(Enum):
    CODE = "code"
    LLM = "llm"
    CODE_WITH_LLM_FIX = "code_with_llm_fix"


@dataclass
class DatasetClassification:
    matches_a: set[str] = field(default_factory=set)
    matches_b: set[str] = field(default_factory=set)
    matches_both: set[str] = field(default_factory=set)
    matches_neither: set[str] = field(default_factory=set)


@dataclass
class TaskResult:
    is_compatible: Optional[bool] = None
    dataset_classification: Optional[DatasetClassification] = None
    source: Optional[ResultSource] = None
    error: Optional[str] = None


@dataclass
class Task:
    task_id: str
    pattern_a: str
    pattern_b: str
    dataset: Optional[list[str]] = None
    status: TaskStatus = TaskStatus.PENDING
    result: TaskResult = field(default_factory=TaskResult)


class TaskManager:
    def __init__(self):
        self._lock = threading.Lock()
        self._current_task: Optional[Task] = None
        self._completed_tasks: dict[str, Task] = {}

    def try_create_task(
        self,
        pattern_a: str,
        pattern_b: str,
        dataset: Optional[list[str]] = None,
    ) -> tuple[Optional[Task], Optional[str]]:
        with self._lock:
            if self._current_task is not None:
                return None, "A task is already running"

            task = Task(
                task_id=str(uuid.uuid4()),
                pattern_a=pattern_a,
                pattern_b=pattern_b,
                dataset=dataset,
                status=TaskStatus.PENDING,
            )
            self._current_task = task
            return task, None

    def get_task(self, task_id: str) -> Optional[Task]:
        with self._lock:
            if self._current_task and self._current_task.task_id == task_id:
                return self._current_task
            return self._completed_tasks.get(task_id)

    def mark_running(self, task_id: str):
        with self._lock:
            if self._current_task and self._current_task.task_id == task_id:
                self._current_task.status = TaskStatus.RUNNING

    def complete_task(self, task_id: str, result: TaskResult, status: TaskStatus):
        with self._lock:
            if self._current_task and self._current_task.task_id == task_id:
                self._current_task.result = result
                self._current_task.status = status
                self._completed_tasks[task_id] = self._current_task
                self._current_task = None


class DatasetValidator:
    @staticmethod
    def classify_dataset(
        pattern_a: str,
        pattern_b: str,
        dataset: list[str],
    ) -> DatasetClassification:
        result = DatasetClassification()

        try:
            regex_a = re.compile(pattern_a)
            regex_b = re.compile(pattern_b)
        except re.error:
            return result

        for item in dataset:
            match_a = regex_a.fullmatch(item) is not None
            match_b = regex_b.fullmatch(item) is not None

            if match_a and match_b:
                result.matches_both.add(item)
            elif match_a:
                result.matches_a.add(item)
            elif match_b:
                result.matches_b.add(item)
            else:
                result.matches_neither.add(item)

        return result

    @staticmethod
    def validate_compatibility(
        is_compatible: bool,
        classification: DatasetClassification,
    ) -> tuple[bool, Optional[str]]:
        """
        Validate compatibility claim against dataset classification.

        If is_compatible=True (A ⊆ B), then matches_a should be empty
        (nothing should match only A without also matching B).
        """
        if is_compatible:
            if classification.matches_a:
                return False, (
                    f"Claimed compatible but found {len(classification.matches_a)} "
                    f"strings matching only A: {list(classification.matches_a)[:5]}"
                )
        return True, None


class OverfittingDetector:
    """
    Detects if Checker implementation is overfitting to specific patterns
    rather than implementing general regex compatibility logic.
    """

    FORBIDDEN_PATTERNS = [
        r"if\s+pattern_a\s*==",
        r"if\s+pattern_b\s*==",
        r"if\s+['\"].*['\"]\s+in\s+pattern",
        r'pattern_a\s*==\s*[\'"]',
        r'pattern_b\s*==\s*[\'"]',
        r'\{[\'"][^}]+[\'"]:\s*(True|False)',
    ]

    @classmethod
    def audit_checker_code(cls, source_code: str) -> tuple[bool, list[str]]:
        """
        Audit Checker class code for overfitting indicators.
        Returns (is_valid, list_of_violations).
        """
        violations = []

        zone_match = re.search(
            r"# OPENCODE OPTIMIZATION ZONE - START.*?# OPENCODE OPTIMIZATION ZONE - END",
            source_code,
            re.DOTALL,
        )
        if not zone_match:
            return True, []

        checker_code = zone_match.group()

        for pattern in cls.FORBIDDEN_PATTERNS:
            matches = re.findall(pattern, checker_code, re.IGNORECASE)
            if matches:
                violations.append(f"Hardcoded pattern detected: {pattern}")

        string_literals = re.findall(r'["\']([^"\']{3,})["\']', checker_code)
        regex_like_literals = [
            s
            for s in string_literals
            if any(c in s for c in r".*+?[](){}|^$\\")
            and s not in ("pattern_a", "pattern_b", "is_compatible")
        ]
        if len(regex_like_literals) > 3:
            violations.append(
                f"Too many regex-like string literals ({len(regex_like_literals)}): "
                f"possible pattern memorization"
            )

        try:
            tree = ast.parse(source_code)
            for node in ast.walk(tree):
                if isinstance(node, ast.Dict):
                    if len(node.keys) > 5:
                        has_pattern_keys = any(
                            isinstance(k, ast.Constant)
                            and isinstance(k.value, str)
                            and any(c in str(k.value) for c in r".*+?[]")
                            for k in node.keys
                            if k is not None
                        )
                        if has_pattern_keys:
                            violations.append(
                                "Large dictionary with pattern-like keys detected: "
                                "possible lookup table overfitting"
                            )
        except SyntaxError:
            pass

        return len(violations) == 0, violations

    @classmethod
    def generate_pattern_variants(
        cls,
        pattern_a: str,
        pattern_b: str,
        count: int = 5,
    ) -> list[tuple[str, str, bool]]:
        """
        Generate semantically similar pattern pairs to test generalization.
        Returns list of (variant_a, variant_b, expected_compatible).
        """
        variants = []

        try:
            re.compile(pattern_a)
            re.compile(pattern_b)
        except re.error:
            return variants

        char_map = {
            "a": "x",
            "b": "y",
            "c": "z",
            "x": "a",
            "y": "b",
            "z": "c",
            "0": "5",
            "1": "6",
            "2": "7",
        }

        def substitute_chars(pattern: str) -> str:
            result = []
            i = 0
            while i < len(pattern):
                if pattern[i] == "\\" and i + 1 < len(pattern):
                    result.append(pattern[i : i + 2])
                    i += 2
                elif pattern[i] in char_map:
                    result.append(char_map[pattern[i]])
                    i += 1
                else:
                    result.append(pattern[i])
                    i += 1
            return "".join(result)

        for _ in range(min(count, 2)):
            var_a = substitute_chars(pattern_a)
            var_b = substitute_chars(pattern_b)
            try:
                re.compile(var_a)
                re.compile(var_b)
                variants.append((var_a, var_b, None))
            except re.error:
                pass

        quantifier_variants = [
            ("+", "*"),
            ("*", "+"),
            ("{2,}", "+"),
            ("{1,}", "+"),
        ]
        for old, new in quantifier_variants[: count - len(variants)]:
            if old in pattern_a or old in pattern_b:
                var_a = pattern_a.replace(old, new, 1)
                var_b = pattern_b.replace(old, new, 1)
                try:
                    re.compile(var_a)
                    re.compile(var_b)
                    variants.append((var_a, var_b, None))
                except re.error:
                    pass

        if len(variants) < count:
            suffix = "".join(random.choices(string.ascii_lowercase, k=2))
            var_a = f"({pattern_a}){suffix}?"
            var_b = f"({pattern_b}){suffix}?"
            try:
                re.compile(var_a)
                re.compile(var_b)
                variants.append((var_a, var_b, None))
            except re.error:
                pass

        return variants[:count]


class OpenCodeClient:
    SESSION_TYPE_OPTIMIZATION = "optimization"
    SESSION_TYPE_VERIFICATION = "verification"

    GENERALIZATION_PRINCIPLES = """
## CRITICAL: GENERALIZATION PRINCIPLES

Your implementation MUST be a GENERAL solution that works for ANY regex patterns.
DO NOT create overfitted solutions that only work for specific pattern strings.

### FORBIDDEN (will be rejected):
- Hardcoded pattern matching: `if pattern_a == "a+" and pattern_b == "a*"`
- Lookup tables mapping specific patterns to results
- String comparisons against literal regex patterns
- Memorizing pattern pairs seen during optimization

### REQUIRED approach:
- Parse and analyze the STRUCTURE of regex patterns
- Compare pattern semantics (what they match), not pattern strings
- Use regex theory: character classes, quantifiers, anchors, groups
- Consider: Is every string that matches A guaranteed to match B?

### Valid implementation strategies:
1. **Regex subset analysis**: Analyze if A's language is a subset of B's language
2. **Structural comparison**: Compare pattern AST/structure
3. **Sampling with bounds**: Generate test strings from A, verify all match B
4. **Simplification rules**: Apply known regex equivalence rules

### Example of WRONG vs RIGHT:

WRONG (overfitting):
```python
def run(self, pattern_a, pattern_b):
    known_pairs = {("a+", "a*"): True, ("[0-9]+", ".*"): True}
    return CheckResult(known_pairs.get((pattern_a, pattern_b), False))
```

RIGHT (general):
```python
def run(self, pattern_a, pattern_b):
    # Generate strings that match pattern_a
    # Verify each one also matches pattern_b
    # If any fails, they're not compatible
    ...
```
"""

    def __init__(self):
        self._client: Optional[Opencode] = None
        self._sessions: dict[str, str] = {}
        self._lock = threading.Lock()

    def _get_client(self) -> Opencode:
        if self._client is None:
            self._client = Opencode(max_retries=2, timeout=300.0)
        return self._client

    def _get_or_create_session(self, session_type: str) -> str:
        with self._lock:
            if session_type not in self._sessions:
                client = self._get_client()
                session = client.session.create()
                self._sessions[session_type] = session.id
            return self._sessions[session_type]

    def _send_message(self, prompt: str, session_type: str) -> Optional[str]:
        session_id = self._get_or_create_session(session_type)
        client = self._get_client()

        try:
            response = client.session.chat(
                id=session_id,
                model_id=MODEL_ID,
                provider_id=PROVIDER_ID,
                parts=[{"type": "text", "text": prompt}],
            )

            result_text = ""
            for part in response.parts:
                if hasattr(part, "text"):
                    result_text += part.text
            return result_text

        except Exception:
            return None

    def optimize_checker(
        self,
        pattern_a: str,
        pattern_b: str,
        error_message: str,
        validation_failure: Optional[str] = None,
        overfitting_violations: Optional[list[str]] = None,
    ) -> tuple[bool, Optional[dict]]:
        prompt = self._build_optimization_prompt(
            pattern_a,
            pattern_b,
            error_message,
            validation_failure,
            overfitting_violations,
        )

        response_text = self._send_message(prompt, self.SESSION_TYPE_OPTIMIZATION)
        if response_text is None:
            return False, None

        return True, self._parse_json_from_text(response_text)

    def verify_compatibility(
        self,
        pattern_a: str,
        pattern_b: str,
    ) -> tuple[bool, Optional[bool]]:
        prompt = f"""Analyze regex compatibility WITHOUT running any code.
Pattern A: {pattern_a}
Pattern B: {pattern_b}

Is the set of strings matched by Pattern A a subset of strings matched by Pattern B?
Respond ONLY with a JSON object: {{"is_compatible": true}} or {{"is_compatible": false}}"""

        response_text = self._send_message(prompt, self.SESSION_TYPE_VERIFICATION)
        if response_text is None:
            return False, None

        parsed = self._parse_json_from_text(response_text)
        if parsed and "is_compatible" in parsed:
            return True, parsed["is_compatible"]
        return False, None

    def _build_optimization_prompt(
        self,
        pattern_a: str,
        pattern_b: str,
        error_message: str,
        validation_failure: Optional[str],
        overfitting_violations: Optional[list[str]],
    ) -> str:
        check_source = CHECK_SCRIPT_PATH.read_text()

        validation_info = ""
        if validation_failure:
            validation_info = f"\nDATASET VALIDATION FAILURE: {validation_failure}"

        overfitting_warning = ""
        if overfitting_violations:
            overfitting_warning = f"""
## OVERFITTING DETECTED - REWRITE REQUIRED

Your previous implementation was REJECTED for overfitting:
{chr(10).join(f"- {v}" for v in overfitting_violations)}

You MUST rewrite using a GENERAL approach. Do NOT hardcode patterns.
"""

        return f"""{self.GENERALIZATION_PRINCIPLES}
{overfitting_warning}

## CURRENT TASK

Fix/implement the Checker class in src/llm_jit/check.py so it correctly determines
if Pattern A is compatible with Pattern B (A's matches are a subset of B's matches).

CURRENT ERROR with patterns:
Pattern A: {pattern_a}
Pattern B: {pattern_b}
Error: {error_message}
{validation_info}

CURRENT SOURCE CODE:
```python
{check_source}
```

RULES:
1. ONLY modify code between "OPENCODE OPTIMIZATION ZONE - START" and "OPENCODE OPTIMIZATION ZONE - END"
2. Keep all logic as Checker class members - no module-level additions
3. The run() method must return a CheckResult with is_compatible boolean
4. MUST use general regex analysis, NOT pattern-specific logic
5. Run tests with: uv run pytest tests/ -v
6. After modification, verify all existing tests still pass

Implement a GENERAL solution, then verify it passes tests."""

    def _parse_json_from_text(self, text: str) -> Optional[dict]:
        try:
            json_match = re.search(r"\{[^{}]*\}", text)
            if json_match:
                return json.loads(json_match.group())
            return None
        except json.JSONDecodeError:
            return None


class CheckRunner:
    def __init__(
        self,
        task_manager: TaskManager,
        opencode_client: OpenCodeClient,
        dataset_validator: DatasetValidator,
        overfitting_detector: OverfittingDetector,
    ):
        self._task_manager = task_manager
        self._opencode = opencode_client
        self._validator = dataset_validator
        self._detector = overfitting_detector

    def run_check(self, task: Task):
        self._task_manager.mark_running(task.task_id)

        success, result, source = self._try_code_check(task)

        if not success:
            optimized, llm_result = self._optimize_and_retry(task, result)
            if optimized:
                success, result, _ = self._try_code_check(task)
                if success:
                    source = ResultSource.CODE_WITH_LLM_FIX
                else:
                    success, result = True, llm_result
                    source = ResultSource.LLM

        if success and source in (ResultSource.CODE, ResultSource.CODE_WITH_LLM_FIX):
            overfitting_ok = self._check_overfitting(task)
            if not overfitting_ok:
                success, result, source = self._try_code_check(task)
                if success:
                    source = ResultSource.CODE_WITH_LLM_FIX

        if success and task.dataset:
            classification = self._validator.classify_dataset(
                task.pattern_a, task.pattern_b, task.dataset
            )
            result.dataset_classification = classification

            valid, failure_reason = self._validator.validate_compatibility(
                result.is_compatible, classification
            )
            if not valid:
                self._optimize_and_retry(
                    task,
                    TaskResult(error=failure_reason),
                    validation_failure=failure_reason,
                )
                success, result, source = self._try_code_check(task)
                if success:
                    source = ResultSource.CODE_WITH_LLM_FIX
                    result.dataset_classification = self._validator.classify_dataset(
                        task.pattern_a, task.pattern_b, task.dataset
                    )

        if success and source == ResultSource.CODE:
            if random.random() < RANDOM_VERIFICATION_PROBABILITY:
                verified, llm_compatible = self._opencode.verify_compatibility(
                    task.pattern_a, task.pattern_b
                )
                if verified and llm_compatible is not None:
                    if result.is_compatible != llm_compatible:
                        self._optimize_and_retry(
                            task,
                            TaskResult(
                                error=f"Code returned {result.is_compatible} but LLM says {llm_compatible}"
                            ),
                        )
                        success, result, source = self._try_code_check(task)
                        if success:
                            source = ResultSource.CODE_WITH_LLM_FIX

        if success:
            result.source = source
            self._task_manager.complete_task(task.task_id, result, TaskStatus.COMPLETED)
        else:
            self._task_manager.complete_task(
                task.task_id,
                TaskResult(error=str(result.error) if result else "Unknown error"),
                TaskStatus.FAILED,
            )

    def _check_overfitting(self, task: Task) -> bool:
        """
        Check for overfitting: code audit + generalization tests.
        Returns True if code passes, False if overfitting detected and re-optimization triggered.
        """
        source_code = CHECK_SCRIPT_PATH.read_text()
        is_valid, violations = self._detector.audit_checker_code(source_code)

        if not is_valid:
            self._optimize_and_retry(
                task,
                TaskResult(error="Overfitting detected in code"),
                overfitting_violations=violations,
            )
            return False

        variants = self._detector.generate_pattern_variants(
            task.pattern_a, task.pattern_b, GENERALIZATION_TEST_COUNT
        )

        for var_a, var_b, _ in variants:
            var_success, var_result, _ = self._run_check_on_patterns(var_a, var_b)
            if not var_success:
                self._optimize_and_retry(
                    task,
                    TaskResult(
                        error=f"Failed on variant patterns ({var_a}, {var_b}): {var_result.error}"
                    ),
                )
                return False

        return True

    def _run_check_on_patterns(
        self, pattern_a: str, pattern_b: str
    ) -> tuple[bool, TaskResult, ResultSource]:
        cmd = [
            sys.executable,
            str(CHECK_SCRIPT_PATH),
            pattern_a,
            pattern_b,
        ]

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=30,
            )

            if result.returncode != 0:
                return (
                    False,
                    TaskResult(error=result.stderr or result.stdout),
                    ResultSource.CODE,
                )

            output = json.loads(result.stdout)
            return (
                True,
                TaskResult(is_compatible=output["is_compatible"]),
                ResultSource.CODE,
            )

        except subprocess.TimeoutExpired:
            return False, TaskResult(error="Check timed out"), ResultSource.CODE
        except json.JSONDecodeError as e:
            return (
                False,
                TaskResult(error=f"Invalid JSON output: {e}"),
                ResultSource.CODE,
            )
        except Exception as e:
            return False, TaskResult(error=str(e)), ResultSource.CODE

    def _try_code_check(self, task: Task) -> tuple[bool, TaskResult, ResultSource]:
        return self._run_check_on_patterns(task.pattern_a, task.pattern_b)

    def _optimize_and_retry(
        self,
        task: Task,
        failed_result: TaskResult,
        validation_failure: Optional[str] = None,
        overfitting_violations: Optional[list[str]] = None,
    ) -> tuple[bool, Optional[TaskResult]]:
        success, llm_response = self._opencode.optimize_checker(
            task.pattern_a,
            task.pattern_b,
            failed_result.error or "Unknown error",
            validation_failure,
            overfitting_violations,
        )

        if not success:
            return False, None

        if llm_response and "is_compatible" in llm_response:
            return True, TaskResult(is_compatible=llm_response["is_compatible"])

        return True, None


task_manager = TaskManager()
opencode_client = OpenCodeClient()
dataset_validator = DatasetValidator()
overfitting_detector = OverfittingDetector()
check_runner = CheckRunner(
    task_manager, opencode_client, dataset_validator, overfitting_detector
)

app = Flask(__name__)


@app.route("/check", methods=["POST"])
def create_check_task():
    data = request.get_json()

    if not data:
        return jsonify({"error": "Request body required"}), 400

    pattern_a = data.get("pattern_a")
    pattern_b = data.get("pattern_b")

    if not pattern_a or not pattern_b:
        return jsonify({"error": "pattern_a and pattern_b are required"}), 400

    dataset = data.get("dataset")
    if dataset is not None and not isinstance(dataset, list):
        return jsonify({"error": "dataset must be a list of strings"}), 400

    task, error = task_manager.try_create_task(pattern_a, pattern_b, dataset)

    if error:
        return jsonify({"error": error}), 409

    thread = threading.Thread(target=check_runner.run_check, args=(task,))
    thread.daemon = True
    thread.start()

    return jsonify(
        {
            "task_id": task.task_id,
            "status": task.status.value,
        }
    ), 202


@app.route("/check/<task_id>", methods=["GET"])
def get_check_result(task_id: str):
    task = task_manager.get_task(task_id)

    if not task:
        return jsonify({"error": "Task not found"}), 404

    response = {
        "task_id": task.task_id,
        "status": task.status.value,
        "pattern_a": task.pattern_a,
        "pattern_b": task.pattern_b,
    }

    if task.status == TaskStatus.COMPLETED:
        response["is_compatible"] = task.result.is_compatible
        if task.result.dataset_classification:
            dc = task.result.dataset_classification
            response["dataset_classification"] = {
                "matches_a_only": list(dc.matches_a),
                "matches_b_only": list(dc.matches_b),
                "matches_both": list(dc.matches_both),
                "matches_neither": list(dc.matches_neither),
            }
        if task.result.source:
            response["result_source"] = task.result.source.value
    elif task.status == TaskStatus.FAILED:
        response["error"] = task.result.error

    return jsonify(response)


@app.route("/source", methods=["GET"])
def get_source():
    try:
        source_code = CHECK_SCRIPT_PATH.read_text()
        return jsonify(
            {
                "source": source_code,
                "path": str(CHECK_SCRIPT_PATH),
            }
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500


def main():
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)


if __name__ == "__main__":
    main()
