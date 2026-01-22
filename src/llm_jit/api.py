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

    GENERALIZATION_PRINCIPLES = """
## CRITICAL: CODE QUALITY & GENERALIZATION REQUIREMENTS

Your implementation MUST be a GENERAL solution for ANY regex patterns.
DO NOT create overfitted solutions that only work for specific patterns.

### FORBIDDEN (will trigger rejection):
- Hardcoded pattern matching: `if pattern_a == "a+" and pattern_b == "a*"`
- Lookup tables mapping specific patterns to results
- String comparisons against literal regex patterns
- Memorizing pattern pairs from optimization history

### CODE QUALITY REQUIREMENTS:

1. **Abstraction First**:
   - Decompose complex logic into focused helper methods
   - Each method: ONE clear responsibility
   - Extract repeated patterns into reusable functions
   - Hide implementation details behind clean interfaces

2. **Modularity & Reusability**:
   - No copy-paste code - use helper methods instead
   - Create pure functions when possible (avoid hidden state)
   - Use appropriate data structures (sets, dicts for O(1) lookups)

3. **Clear, Self-Documenting Code**:
   - Descriptive method names (_generate_samples, _parse_structure)
   - Minimal, focused docstrings explaining WHY not just WHAT
   - Comment only complex logic (regex parsing, edge cases)
   - Let code structure guide the reader

4. **Optimization Awareness**:
   - Prefer O(n) over O(2^n) where possible
   - Cache expensive operations (compile regex once)
   - Use efficient data structures (set for deduplication)
   - Avoid redundant computations in loops

### REQUIRED Implementation Strategy:

1. **Pattern Structure Analysis**:
   - Parse regex grammar (character classes, quantifiers, anchors)
   - Build abstract representation of pattern language
   - Use this for efficient comparison before expensive sampling

2. **Algorithmic Subset Testing**:
   - If possible, use formal subset tests (e.g., special cases)
   - Fallback: sampling-based verification with clear bounds
   - Early exit on first counterexample found

3. **Recommended Implementation Structure**:

```python
class Checker:
    # High-level orchestration - delegates to focused helpers
    def run(self, pattern_a: str, pattern_b: str) -> CheckResult:
        # 1. Validate patterns are well-formed
        # 2. Analyze pattern structures efficiently
        # 3. Test subset relation with clear algorithm
        # 4. Return result early on counterexample
        pass

    def _parse_pattern(self, pattern: str) -> PatternInfo:
        # Extract structure: char classes, quantifiers, anchors
        # Return structured info for O(1) operations
        pass

    def _sample_language(self, pattern: str, count: int) -> list[str]:
        # Generate samples respecting pattern structure
        # Use pattern-specific constraints for efficiency
        pass

    def _test_subset(self, samples: list[str], pattern_b: str) -> bool:
        # Clear, simple loop - return False on first failure
        pass
```

### Example of WRONG vs RIGHT:

**WRONG (overfitting)**:
```python
def run(self, pattern_a, pattern_b):
    if pattern_a == "a+" and pattern_b == "a*":  # Hardcoded!
        return CheckResult(is_compatible=True)
    return CheckResult(is_compatible=False)
```

**RIGHT (abstract, general)**:
```python
def run(self, pattern_a, pattern_b: str) -> CheckResult:
    # Parse structure once - O(len(pattern))
    structure_a = self._parse_pattern(pattern_a)
    structure_b = self._parse_pattern(pattern_b)
    
    # Efficient comparison using structure
    if not self._is_subset_by_structure(structure_a, structure_b):
        return CheckResult(is_compatible=False)
    
    # Sampling with early exit
    for sample in self._sample_language(pattern_a, 100):
        if not pattern_b.fullmatch(sample):
            return CheckResult(is_compatible=False)
    
    return CheckResult(is_compatible=True)
```

Remember: Better to have 5 focused methods than 1 monolithic 200-line function.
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
        """
        Send message to OpenCode SDK and get response.

        Args:
            prompt: The message/prompt to send
            session_type: Type of session (optimization or verification)

        Returns:
            Response text from OpenCode, or None if request fails

        Logs:
            Progress messages printed to stdout for monitoring
        """
        session_id = self._get_or_create_session(session_type)
        client = self._get_client()

        try:
            print(f"[OpenCode] Sending {session_type} request...")
            print(f"[OpenCode] Model: {MODEL_ID}/{PROVIDER_ID}")
            print(f"[OpenCode] Session ID: {session_id}")

            response = client.session.chat(
                id=session_id,
                model_id=MODEL_ID,
                provider_id=PROVIDER_ID,
                parts=[{"type": "text", "text": prompt}],
            )

            print(f"[OpenCode] Response received, processing...")

            result_text = ""
            for part in response.parts:
                if hasattr(part, "text"):
                    result_text += part.text

            print(f"[OpenCode] {session_type} request completed")
            return result_text

        except Exception as e:
            print(f"[OpenCode] Error in {session_type} request: {e}")
            return None

    def optimize_checker(
        self,
        pattern_a: str,
        pattern_b: str,
        error_message: str,
        validation_failure: Optional[str] = None,
        overfitting_violations: Optional[list[str]] = None,
    ) -> tuple[bool, Optional[dict]]:
        """
        Optimize checker implementation using OpenCode.

        Sends a prompt to OpenCode to implement/fix the Checker class
        in check.py. The prompt includes current error/failure context.

        Args:
            pattern_a: Pattern A (should be subset)
            pattern_b: Pattern B (should be superset)
            error_message: Current error or failure reason
            validation_failure: Optional dataset validation failure message
            overfitting_violations: Optional list of overfitting violations

        Returns:
            Tuple of (success, response_dict) where:
            - success: True if OpenCode request succeeded
            - response_dict: Parsed JSON response or None

        Logs:
            Prints progress messages to stdout for monitoring optimization process
        """
        prompt = self._build_optimization_prompt(
            pattern_a,
            pattern_b,
            error_message,
            validation_failure,
            overfitting_violations,
        )

        print(
            f"[OpenCode] Starting optimization for patterns: {pattern_a} ⊆ {pattern_b}"
        )
        if validation_failure:
            print(f"[OpenCode] Validation failure: {validation_failure}")
        if overfitting_violations:
            print(f"[OpenCode] Overfitting violations: {len(overfitting_violations)}")

        response_text = self._send_message(prompt, self.SESSION_TYPE_OPTIMIZATION)
        if response_text is None:
            print("[OpenCode] Optimization request failed - no response from OpenCode")
            return False, None

        response_dict = self._parse_json_from_text(response_text)
        if response_dict and "is_compatible" in response_dict:
            print(
                f"[OpenCode] Optimization succeeded, got result: {response_dict['is_compatible']}"
            )
        else:
            print("[OpenCode] Optimization succeeded but no is_compatible in response")
        return True, response_dict

    def _build_optimization_prompt(
        self,
        pattern_a: str,
        pattern_b: str,
        error_message: str,
        validation_failure: Optional[str],
        overfitting_violations: Optional[list[str]],
    ) -> str:
        """
        Build optimization prompt for OpenCode.

        The prompt guides LLM to implement/fix the Checker class
        in check.py with emphasis on abstraction, modularity, and optimization.

        Optimization Guidelines:
        - Break down complex logic into smaller, reusable helper methods
        - Avoid code duplication
        - Use clear, descriptive method names
        - Document non-obvious logic (regex parsing, edge cases)
        - Prefer algorithmic solutions over brute force where applicable

        Args:
            pattern_a: Pattern A (should be subset)
            pattern_b: Pattern B (should be superset)
            error_message: Current error or failure reason
            validation_failure: Optional dataset validation failure
            overfitting_violations: Optional list of overfitting violations

        Returns:
            Complete prompt string for OpenCode optimization
        """
        # Read current implementation (if any exists)
        try:
            check_source = CHECK_SCRIPT_PATH.read_text()
        except FileNotFoundError:
            check_source = "# No existing implementation"

        # Build prompt with focus on code quality
        overfitting_warning = ""
        if overfitting_violations:
            overfitting_warning = f"""
## OVERFITTING DETECTED - MUST REWRITE

Your previous implementation was REJECTED for overfitting:
{chr(10).join(f"- {v}" for v in overfitting_violations)}

You MUST rewrite using a GENERAL approach with better abstraction.
"""
        else:
            overfitting_warning = ""

        validation_info = ""
        if validation_failure:
            validation_info = f"\nDATASET VALIDATION FAILURE: {validation_failure}"
        else:
            validation_info = ""

        return f"""{self.GENERALIZATION_PRINCIPLES}
{overfitting_warning}

## OPTIMIZATION TASK

Fix or implement the Checker class in {CHECK_SCRIPT_PATH}
to correctly determine if Pattern A is compatible with Pattern B.

### Current Error
Pattern A: {pattern_a}
Pattern B: {pattern_b}
Error: {error_message}
{validation_info}

### Implementation Requirements

**CODE QUALITY - CRITICAL:**

1. **Abstraction First**:
   - Decompose complex logic into focused helper methods
   - Each method should do ONE thing well
   - Extract repeated patterns into reusable functions
   - Hide implementation details behind clean interfaces

2. **Modularity & Reusability**:
   - Avoid copy-paste code
   - Create helper methods for common operations
   - Use data structures (sets, dicts) effectively
   - Helper methods should be pure functions when possible

3. **Clear Naming**:
   - Method names should describe WHAT they do
   - Use verbs for actions (_generate_samples, _extract_chars)
   - Use nouns for data structures (char_set, alphabet)
   - Avoid cryptic abbreviations

4. **Optimization Awareness**:
   - Prefer O(1) or O(n) over O(2^n) where applicable
   - Avoid redundant computations
   - Cache expensive operations (regex compilation)
   - Use efficient data structures (set for deduplication)

5. **Documentation**:
   - Add docstrings for non-trivial methods
   - Comment complex regex parsing logic
   - Document edge cases and assumptions
   - Explain WHY, not just WHAT

### Current Implementation Status
"""
        if check_source != "# No existing implementation":
            # Only show implementation if it exists (not just the stub)
            check_prompt += f"""
```python
{check_source}
```

### Rules
1. ONLY modify code between "OPENCODE OPTIMIZATION ZONE - START" and "OPENCODE OPTIMIZATION ZONE - END"
2. Keep all logic as Checker class members - no module-level additions
3. The run() method must return a CheckResult with is_compatible boolean
4. MUST use general regex analysis, NOT pattern-specific logic
5. Run tests with: uv run pytest tests/ -v
6. After modification, verify all existing tests still pass

Implement an OPTIMIZED and ABSTRACT solution, then verify it passes tests.
"""
        else:
            check_prompt += """
### Current Implementation Status
No implementation exists yet - this is the initial state.
"""

        check_prompt += """

### What NOT to Do
- Do NOT create a monolithic run() method with 200+ lines
- Do NOT use nested if/else chains longer than 3 levels
- Do NOT duplicate regex parsing logic in multiple places
- Do NOT inline complex character extraction logic

### Recommended Implementation Structure
```python
class Checker:
    def run(self, pattern_a: str, pattern_b: str) -> CheckResult:
        # High-level orchestration - delegates to helpers
        pass

    def _sample_from_pattern(self, pattern: str, count: int) -> list[str]:
        # Handle sampling logic separately
        pass

    def _parse_regex_structure(self, pattern: str) -> RegexStructure:
        # Abstract pattern parsing - avoid duplication
        pass

    def _test_subset_relation(self, samples: list[str], pattern_b: str) -> bool:
        # Efficient subset testing
        pass

    def _validate_patterns(self, pattern_a: str, pattern_b: str) -> bool:
        # Pattern validation before expensive sampling
        pass
```

Remember: Better to have 5 well-abstracted methods than 1 giant method.
"""

        return check_prompt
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
        """
        Execute the complete check workflow for a task.

        This is the main entry point for checking pattern compatibility.
        Orchestrates the following steps:
        1. Mark task as running
        2. Try code execution
        3. If code fails, trigger OpenCode optimization
        4. Check for overfitting (if code succeeds)
        5. Validate with dataset (if provided)
        6. Random LLM verification (10% of successful code runs)
        7. Complete task (success or failure)

        Args:
            task: Task containing pattern_a, pattern_b, and optional dataset

        Logs:
            Prints comprehensive progress information for each stage
        """
        print(
            f"[Task {task.task_id}] Starting check: {task.pattern_a} ⊆ {task.pattern_b}"
        )
        if task.dataset:
            print(
                f"[Task {task.task_id}] Dataset provided with {len(task.dataset)} items"
            )

        self._task_manager.mark_running(task.task_id)
        print(f"[Task {task.task_id}] Status: running")

        success, result, source = self._try_code_check(task)

        if not success:
            print(
                f"[Task {task.task_id}] Initial check failed, triggering optimization..."
            )
            optimized, llm_result = self._optimize_and_retry(task, result)
            if optimized:
                print(f"[Task {task.task_id}] Retrying with optimized code...")
                success, result, _ = self._try_code_check(task)
                if success:
                    print(f"[Task {task.task_id}] Optimized code check succeeded")
                    source = ResultSource.CODE_WITH_LLM_FIX
                else:
                    print(
                        f"[Task {task.task_id}] Using direct LLM result: {llm_result.is_compatible}"
                    )
                    success, result = True, llm_result
                    source = ResultSource.LLM

        if success and source in (ResultSource.CODE, ResultSource.CODE_WITH_LLM_FIX):
            print(f"[Task {task.task_id}] Checking for overfitting...")
            overfitting_ok = self._check_overfitting(task)
            if not overfitting_ok:
                print(f"[Task {task.task_id}] Overfitting detected, re-optimizing...")
                success, result, source = self._try_code_check(task)
                if success:
                    print(f"[Task {task.task_id}] Re-optimized code check succeeded")
                    source = ResultSource.CODE_WITH_LLM_FIX
            else:
                print(f"[Task {task.task_id}] Overfitting check passed")

        if success and task.dataset:
            print(f"[Task {task.task_id}] Validating with dataset...")
            classification = self._validator.classify_dataset(
                task.pattern_a, task.pattern_b, task.dataset
            )
            result.dataset_classification = classification
            print(f"[Task {task.task_id}] Dataset classification:")
            print(f"  - matches_a_only: {len(classification.matches_a)}")
            print(f"  - matches_b_only: {len(classification.matches_b)}")
            print(f"  - matches_both: {len(classification.matches_both)}")
            print(f"  - matches_neither: {len(classification.matches_neither)}")

            valid, failure_reason = self._validator.validate_compatibility(
                result.is_compatible, classification
            )
            if not valid:
                print(
                    f"[Task {task.task_id}] Dataset validation FAILED: {failure_reason}"
                )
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
                print(
                    f"[Task {task.task_id}] Random LLM verification triggered (10% probability)"
                )
                verified, llm_compatible = self._opencode.verify_compatibility(
                    task.pattern_a, task.pattern_b
                )
                if verified and llm_compatible is not None:
                    code_result = result.is_compatible
                    llm_result = llm_compatible
                    if code_result != llm_result:
                        print(
                            f"[Task {task.task_id}] MISMATCH detected: code={code_result} vs llm={llm_result}"
                        )
                        self._optimize_and_retry(
                            task,
                            TaskResult(
                                error=f"Code returned {code_result} but LLM says {llm_result}"
                            ),
                        )
                        success, result, source = self._try_code_check(task)
                        if success:
                            source = ResultSource.CODE_WITH_LLM_FIX
                    else:
                        print(
                            f"[Task {task.task_id}] LLM verification: code and LLM agree"
                        )
                else:
                    print(f"[Task {task.task_id}] LLM verification failed")
            else:
                print(
                    f"[Task {task.task_id}] No LLM verification (not in 10% probability)"
                )

        if success:
            result.source = source
            self._task_manager.complete_task(task.task_id, result, TaskStatus.COMPLETED)
            print(
                f"[Task {task.task_id}] COMPLETED with result: {result.is_compatible}"
            )
            print(f"[Task {task.task_id}] Result source: {source.value}")
        else:
            self._task_manager.complete_task(
                task.task_id,
                TaskResult(error=str(result.error) if result else "Unknown error"),
                TaskStatus.FAILED,
            )
            print(
                f"[Task {task.task_id}] FAILED with error: {result.error if result else 'Unknown error'}"
            )

    def _check_overfitting(self, task: Task) -> bool:
        """
        Check for overfitting: code audit + generalization tests.
        Returns True if code passes, False if overfitting detected and re-optimization triggered.

        Note: If re-optimization is triggered but fails or times out,
        task may remain in running state. This is a known limitation.

        Args:
            task: Task containing pattern_a and pattern_b

        Returns:
            True if code passes all checks, False if re-optimization triggered

        Logs:
            Prints overfitting detection progress and generalization test results
        """
        print(
            f"[Overfit] Starting overfitting check for patterns: {task.pattern_a} ⊆ {task.pattern_b}"
        )

        source_code = CHECK_SCRIPT_PATH.read_text()
        is_valid, violations = self._detector.audit_checker_code(source_code)

        if not is_valid:
            print(
                f"[Overfit] Code audit FAILED - {len(violations)} violations detected"
            )
            for violation in violations[:3]:  # Show first 3 violations
                print(f"[Overfit]   - {violation}")
            try:
                self._optimize_and_retry(
                    task,
                    TaskResult(error="Overfitting detected in code"),
                    overfitting_violations=violations,
                )
            except Exception as e:
                # If OpenCode optimization fails, log and continue
                # Better to use potentially overfitted code than hang forever
                print(f"[Overfit] WARNING: Re-optimization failed: {e}")
            return False

        print(
            f"[Overfit] Code audit PASSED - checking generalization with {GENERALIZATION_TEST_COUNT} variants"
        )
        variants = self._detector.generate_pattern_variants(
            task.pattern_a, task.pattern_b, GENERALIZATION_TEST_COUNT
        )

        passed_variants = 0
        for var_a, var_b, _ in variants:
            print(f"[Overfit] Testing variant: ({var_a}, {var_b})")
            var_success, var_result, _ = self._run_check_on_patterns(var_a, var_b)
            if not var_success:
                print(f"[Overfit]   Variant FAILED: {var_result.error}")
                try:
                    self._optimize_and_retry(
                        task,
                        TaskResult(
                            error=f"Failed on variant patterns ({var_a}, {var_b}): {var_result.error}"
                        ),
                    )
                except Exception as e:
                    print(f"[Overfit] WARNING: Variant re-optimization failed: {e}")
                return False
            passed_variants += 1

        print(
            f"[Overfit] Generalization test PASSED - {passed_variants}/{len(variants)} variants passed"
        )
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
        """
        Trigger OpenCode optimization and retry the check.

        Called when the initial code check fails, dataset validation fails,
        or overfitting is detected. Sends the failure context to OpenCode
        to get a fixed implementation.

        Args:
            task: Task containing pattern_a and pattern_b
            failed_result: Result from the failed check
            validation_failure: Optional dataset validation failure message
            overfitting_violations: Optional list of overfitting violations

        Returns:
            Tuple of (success, TaskResult) where:
            - success: True if OpenCode request succeeded
            - TaskResult: Updated result or None

        Logs:
            Prints retry progress and outcomes
        """
        print(
            f"[Retry] Triggering optimization for patterns: {task.pattern_a} ⊆ {task.pattern_b}"
        )
        if failed_result.error:
            print(f"[Retry] Failure reason: {failed_result.error}")

        success, llm_response = self._opencode.optimize_checker(
            task.pattern_a,
            task.pattern_b,
            failed_result.error or "Unknown error",
            validation_failure,
            overfitting_violations,
        )

        if not success:
            print("[Retry] Optimization request failed - cannot retry")
            return False, None

        if llm_response and "is_compatible" in llm_response:
            print(
                f"[Retry] Optimization succeeded, using LLM result: {llm_response['is_compatible']}"
            )
            return True, TaskResult(is_compatible=llm_response["is_compatible"])

        print(
            "[Retry] Optimization succeeded but no is_compatible in response - will retry code"
        )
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
