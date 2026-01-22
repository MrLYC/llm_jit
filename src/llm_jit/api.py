#!/usr/bin/env python3
import json
import os
import random
import re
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


class OpenCodeClient:
    SESSION_TYPE_OPTIMIZATION = "optimization"
    SESSION_TYPE_VERIFICATION = "verification"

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
    ) -> tuple[bool, Optional[dict]]:
        prompt = self._build_optimization_prompt(
            pattern_a, pattern_b, error_message, validation_failure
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
    ) -> str:
        check_source = CHECK_SCRIPT_PATH.read_text()

        validation_info = ""
        if validation_failure:
            validation_info = f"\nDATASET VALIDATION FAILURE: {validation_failure}"

        return f"""You are optimizing a regex compatibility checker.

TASK: Fix/implement the Checker class in src/llm_jit/check.py so it correctly determines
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
4. Run tests with: uv run pytest tests/ -v
5. After modification, verify all existing tests still pass

Implement a working solution, then verify it passes tests."""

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
    ):
        self._task_manager = task_manager
        self._opencode = opencode_client
        self._validator = dataset_validator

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

    def _try_code_check(self, task: Task) -> tuple[bool, TaskResult, ResultSource]:
        cmd = [
            sys.executable,
            str(CHECK_SCRIPT_PATH),
            task.pattern_a,
            task.pattern_b,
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

    def _optimize_and_retry(
        self,
        task: Task,
        failed_result: TaskResult,
        validation_failure: Optional[str] = None,
    ) -> tuple[bool, Optional[TaskResult]]:
        success, llm_response = self._opencode.optimize_checker(
            task.pattern_a,
            task.pattern_b,
            failed_result.error or "Unknown error",
            validation_failure,
        )

        if not success:
            return False, None

        if llm_response and "is_compatible" in llm_response:
            return True, TaskResult(is_compatible=llm_response["is_compatible"])

        return True, None


task_manager = TaskManager()
opencode_client = OpenCodeClient()
dataset_validator = DatasetValidator()
check_runner = CheckRunner(task_manager, opencode_client, dataset_validator)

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
