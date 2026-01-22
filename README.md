# LLM-JIT

Self-optimizing regex compatibility checker powered by LLM (Large Language Model) just-in-time code generation.

## Overview

LLM-JIT is a Python service that determines whether two regular expressions are **compatible** — where Pattern A's match set is a subset of Pattern B's match set.

The unique feature: when the code-based checker fails or produces incorrect results, the system automatically invokes OpenCode to fix and optimize the checker implementation at runtime.

## Concepts

### Regex Compatibility

Pattern A is **compatible** with Pattern B if and only if every string matched by A is also matched by B.

```
matches(A) ⊆ matches(B)
```

Examples:
- `a+` is compatible with `a*` ✓ (all "a", "aa", "aaa"... are matched by both)
- `[a-z]+` is NOT compatible with `[0-9]+` ✗ (no overlap)
- `hello` is compatible with `.*` ✓ ("hello" matches `.*`)

### Self-Optimization Flow

```
┌─────────────────────────────────────────────────────────┐
│                         API Request                              │
│         POST /check {pattern_a, pattern_b, dataset?}             │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────┐
│                    Run check.py (subprocess)                     │
│                  Execute Checker.run() method                    │
└─────────────────────────────────────────────────────────────────┘
                                │
                    ┌───────────┴───────────┐
                    │                       │
                    ▼                       ▼
              ┌──────────┐           ┌──────────────┐
              │ Success  │           │   Exception  │
              │  (code)  │           │   or Error   │
              └──────────┘           └──────────────┘
                    │                       │
                    ▼                       ▼
        ┌───────────────────┐    ┌──────────────────────────┐
        │ Dataset Validation│    │   OpenCode SDK           │
        │ (if dataset given)│    │   Optimize Checker class │
        │ Classify & verify │    │   (optimization session) │
        └───────────────────┘    └──────────────────────────┘
                    │                       │
                    │                       ▼
                    │         ┌──────────────────────────┐
                    ▼         │   Retry check.py         │
                              │   (code_with_llm_fix)    │
                              └──────────────────────────┘
                    │                       │
                    ▼                       ▼
              ┌─────────────────────────────────────────┐
              │              Return Result              │
              │   {is_compatible, result_source, ...}   │
              └─────────────────────────────────────────┘
```

### Dataset Validation

When a dataset (list of test strings) is provided:

1. **Classification**: Each string is classified by which patterns it matches:
   - `matches_a_only`: Matches Pattern A but not B
   - `matches_b_only`: Matches Pattern B but not A  
   - `matches_both`: Matches both patterns
   - `matches_neither`: Matches neither pattern

2. **Verification**: If `is_compatible=true` is claimed but `matches_a_only` is non-empty, this is a contradiction (A ⊆ B means nothing should match only A). This triggers re-optimization.

3. **Independence**: The dataset is NOT passed to check.py or OpenCode — it's used purely for validation in api.py.

### Session Separation

OpenCode uses separate sessions for different purposes:
- **Optimization Session**: For implementing/fixing the Checker class code
- **Verification Session**: ~~For LLM-based regex compatibility analysis (random spot checks)~~

### Data-Driven Optimization

The system uses dataset validation as the primary trigger for re-optimization:

1. When dataset is provided:
   - API classifies each string against both patterns
   - Validates the result against the classification
   - If validation fails (e.g., compatible=true but strings match only A), triggers OpenCode optimization
   - Continues until dataset validation passes

2. When dataset is NOT provided:
   - Relies on code execution success/failure
   - Only optimizes on actual errors or overfitting detection

### Anti-Overfitting Protection

The system prevents the LLM from generating pattern-specific (overfitted) implementations:

1. **Code Audit**: After successful code execution, the `OverfittingDetector` scans the generated code for:
   - Hardcoded pattern comparisons (`if pattern_a == "a+"`)
   - Lookup tables mapping specific patterns to results
   - Excessive regex string literals (pattern memorization)

2. **Generalization Testing**: Generates semantically similar pattern variants and verifies the code handles them correctly:
   - Character substitutions (`a+` → `x+`)
   - Quantifier variations (`+` → `*`, `{2,}` → `+`)
   - Pattern wrapping with optional suffixes

3. **Prompt Engineering**: The optimization prompt includes explicit `GENERALIZATION_PRINCIPLES` that instruct OpenCode to implement general regex analysis algorithms, not pattern-specific logic.

If overfitting is detected, the code is rejected and re-optimization is triggered with detailed violation feedback.

## Installation

```bash
# Clone the repository
git clone <repo-url>
cd llm-jit

# Install dependencies with uv
make install

# Or manually
uv sync
```

## Usage

### Start the API Server

```bash
make run
# or
uv run llm-jit-api
```

Server starts at `http://localhost:5000`

### Debug Interface

A debug UI is available at `/` for interactive testing and monitoring:

- **Left panel**:
  - Pattern A and Pattern B input fields
  - Optional dataset input (multiline text area)
  - Submit button: Creates check task
  - Refresh button: Gets task result and updates code display
  - Results display with task status, compatibility, and dataset classification

- **Right panel**:
  - Real-time code display from `/source` endpoint
  - Shows current `check.py` implementation
  - Updates automatically on refresh

The debug page provides:
- Real-time task monitoring
- Source code inspection
- Result visualization with dataset classification
- Progress logs displayed in browser console

### API Endpoints

#### 1. Debug UI

```bash
GET /
```

Returns an interactive HTML page for testing and monitoring the regex compatibility checker.

#### 2. Create Check Task

```bash
POST /check
Content-Type: application/json

{
    "pattern_a": "a+",
    "pattern_b": "a*",
    "dataset": ["a", "aa", "aaa", "", "b", "123"]  # optional: list of test strings
}
```

Response:
```json
{
    "task_id": "uuid-xxx",
    "status": "pending"
}
```

**Note**: Only one task can run at a time. Returns 409 if a task is already running.

#### 3. Get Task Result

```bash
GET /check/<task_id>
```

Response (completed):
```json
{
    "task_id": "uuid-xxx",
    "status": "completed",
    "pattern_a": "a+",
    "pattern_b": "a*",
    "is_compatible": true,
    "result_source": "code",
    "dataset_classification": {
        "matches_a_only": [],
        "matches_b_only": [""],
        "matches_both": ["a", "aa", "aaa"],
        "matches_neither": ["b", "123"]
    }
}
```

Result source values:
- `"code"`: Result from code execution
- `"llm"`: Result directly from LLM (code failed)
- `"code_with_llm_fix"`: Result from code after LLM optimization

Response (pending):
```json
{
    "task_id": "uuid-xxx",
    "status": "running",
    "pattern_a": "a+",
    "pattern_b": "a*"
}
```

#### 4. Get Source Code

```bash
GET /source
```

Returns the current `check.py` implementation (including LLM-generated optimizations) as plain text.

### CLI Usage

```bash
# Run checker directly
uv run llm-jit-check "a+" "a*"
```

Output:
```json
{"is_compatible": true, "pattern_a": "a+", "pattern_b": "a*"}
```

## Project Structure

```
llm-jit/
├── src/llm_jit/
│   ├── __init__.py
│   ├── api.py          # Flask API + OpenCode SDK + Dataset validation
│   └── check.py        # Checker class (LLM-optimized zone)
├── tests/
│   ├── __init__.py
│   └── test_checker.py # Unit tests
├── pyproject.toml
├── Makefile
└── README.md
```

### check.py Structure

```python
# ============================================================================
# OPENCODE OPTIMIZATION ZONE - START
# OpenCode may only modify code WITHIN this zone.
# ============================================================================

class Checker:
    def run(self, pattern_a: str, pattern_b: str) -> CheckResult:
        # Initially raises NotImplementedError
        # OpenCode will implement and optimize this method
        raise NotImplementedError(...)

# ============================================================================
# OPENCODE OPTIMIZATION ZONE - END
# ============================================================================
```

OpenCode can ONLY modify code within the optimization zone. All logic must be Checker class members — no module-level pollution.

## Configuration

Environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `PORT` | 5000 | API server port |
| `OPENCODE_MODEL_ID` | opencode/glm-4.7-free | LLM model ID |
| `OPENCODE_PROVIDER_ID` | opencode | LLM provider |

## Development

```bash
# Run tests
make test

# Run linter
make lint

# Format code
make format

# Clean build artifacts
make clean
```

## How It Works

### 1. Initial State

`Checker.run()` raises `NotImplementedError` - this is the initial state before any OpenCode optimization.

### 2. First Request

- API receives POST `/check` request
- API spawns background thread to run `CheckRunner.run_check(task)`
- Thread calls `check.py` subprocess with pattern_a and pattern_b

### 3. Initial Check

**Subprocess Execution**:
- `check.py` is executed as subprocess: `python check.py pattern_a pattern_b`
- Subprocess reads `Checker.run()` method
- `Checker.run()` raises `NotImplementedError`
- Subprocess exits with error

**Error Handling**:
- API catches subprocess failure
- Error message passed to OpenCode for optimization

### 4. OpenCode Optimization

**Optimization Request**:
- API sends detailed optimization prompt to OpenCode
- Prompt includes:
  - Current error (from subprocess)
  - Pattern A and Pattern B that failed
  - Current source code (from `check.py`)
  - Dataset validation failure (if applicable)
  - Overfitting violations (if applicable)
  - **Code quality guidelines** (emphasis on abstraction, modularity, optimization)

**OpenCode Response**:
- OpenCode implements/fixes `Checker.run()` method
- Runs unit tests: `uv run pytest tests/ -v`
- Writes updated implementation to `check.py`
- API reads new implementation and retries check

**Code Quality Requirements** (enforced via prompt):
1. **Abstraction First**: Break down complex logic into focused helper methods
2. **Modularity**: Single responsibility methods, avoid code duplication
3. **Clear Naming**: Descriptive method names (`_parse_pattern`, `_sample_language`)
4. **Optimization Awareness**: Prefer O(n) over O(2^n), cache expensive operations
5. **Documentation**: Add docstrings and comments for non-trivial logic

**Forbidden Patterns** (will trigger rejection):
- Hardcoded pattern comparisons (`if pattern_a == "a+"`)
- Lookup tables mapping specific patterns to results
- String comparisons against literal regex patterns
- Pattern memorization from optimization history

### 5. Retry with Optimized Code

- API retries `check.py` subprocess with same patterns
- Subprocess executes new `Checker.run()` implementation
- **Success**: Task completes successfully
- **Failure**: If code still fails, API may use direct LLM result

### 6. Dataset Validation (Primary Re-optimization Trigger)

When a dataset is provided:

1. **API classifies** each string in the dataset:
   - Compiles both regex patterns
   - Tests each string against both patterns using `fullmatch()`
   - Categorizes into: `matches_a_only`, `matches_b_only`, `matches_both`, `matches_neither`

2. **Validation Logic**:
   - If `is_compatible=true` but `matches_a_only` is non-empty: **INVALID**
   - A ⊆ B means no string should match A without also matching B
   - This contradiction triggers immediate re-optimization

3. **Re-optimization Flow**:
   - API sends optimization request with detailed validation failure
   - OpenCode fixes the issue
   - API retries check → success
   - Validation runs again
   - Loop continues until validation passes

4. **Independence**: The dataset is NOT passed to `check.py` or OpenCode
   - Used purely for validation in `api.py`

### 7. Overfitting Detection (After Successful Code)

After code execution succeeds:

1. **Code Audit**: `OverfittingDetector.audit_checker_code()` scans for:
   - Hardcoded pattern comparisons
   - Lookup tables
   - Excessive regex string literals

2. **Generalization Testing**: Generates 5 pattern variants:
   - Character substitutions (e.g., `a+` → `x+`)
   - Quantifier variations (e.g., `+` → `*`)
   - Tests each variant with the new code

3. **Re-optimization if Overfitting Detected**:
   - Violation details sent to OpenCode
   - Code rejected and rewritten with general approach
   - Task retried with new implementation

### 8. Anti-Overfitting Prompt Engineering

The optimization prompt includes explicit guidelines:

```
## CRITICAL: CODE QUALITY & GENERALIZATION REQUIREMENTS

Your implementation MUST be a GENERAL solution for ANY regex patterns.
DO NOT create overfitted solutions that only work for specific patterns.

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
   - Descriptive method names (_generate_samples, _parse_pattern)
   - Minimal, focused docstrings explaining WHY not just WHAT
   - Comment only complex logic (regex parsing, edge cases)
   - Let code structure guide the reader

4. **Optimization Awareness**:
   - Prefer O(n) over O(2^n) where applicable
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

class Checker:
    def run(self, pattern_a: str, pattern_b: str) -> CheckResult:
        # High-level orchestration - delegates to focused helpers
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

Remember: Better to have 5 well-abstracted methods than 1 monolithic 200-line function.
```

### 9. Task Completion

- API marks task as `COMPLETED`
- Returns final result to client
- All progress logged to stdout for monitoring

## Progress Monitoring

All API operations log progress to stdout:

```
[Task <task_id>] Starting check: A ⊆ B
[Task <task_id>] Dataset provided with N items
[Task <task_id>] Status: running
[Task <task_id>] Initial check failed, triggering optimization...
[OpenCode] Starting optimization for patterns: A ⊆ B
[OpenCode] Sending optimization request...
[OpenCode] Model: opencode/glm-4.7-free/opencode
[OpenCode] Session ID: ses_xxx
[OpenCode] Response received, processing...
[OpenCode] Optimization request completed
[OpenCode] Optimization succeeded, got result: True
[Task <task_id>] Retrying with optimized code...
[Task <task_id>] Optimized code check succeeded
[Task <task_id>] Validating with dataset...
[Task <task_id>] Dataset classification:
  - matches_a_only: 0
  - matches_b_only: 1
  - matches_both: 3
  - matches_neither: 2
[Task <task_id>] COMPLETED with result: True
[Task <task_id>] Result source: code_with_llm_fix
```

## License

MIT
