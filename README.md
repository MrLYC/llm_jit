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
┌─────────────────────────────────────────────────────────────────┐
│                         API Request                              │
│         POST /check {pattern_a, pattern_b, dataset?}             │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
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
                    │         │   Retry check.py         │
                    │         │   (code_with_llm_fix)    │
                    │         └──────────────────────────┘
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
- **Verification Session**: For LLM-based regex compatibility analysis (random spot checks)

### Random Verification

Even when code execution succeeds, 10% of requests trigger LLM verification to catch implementation bugs. If the LLM disagrees with the code result, it triggers re-optimization.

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

### API Endpoints

#### 1. Create Check Task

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

#### 2. Get Task Result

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

#### 3. Get Source Code

```bash
GET /source
```

Returns current `check.py` implementation (including LLM-generated optimizations).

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
| `OPENCODE_MODEL_ID` | claude-sonnet-4-20250514 | LLM model ID |
| `OPENCODE_PROVIDER_ID` | anthropic | LLM provider |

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

1. **Initial State**: `Checker.run()` raises `NotImplementedError`

2. **First Request**: 
   - API calls `check.py` subprocess
   - Subprocess fails with `NotImplementedError`
   - API triggers OpenCode (optimization session) to implement `Checker.run()`
   - OpenCode writes implementation, runs tests
   - API retries `check.py` → success

3. **Dataset Validation** (if dataset provided):
   - API classifies each string against both patterns
   - Validates result against classification (e.g., if compatible, no string should match only A)
   - Mismatch triggers re-optimization with failure details

4. **Random Spot Check** (10% of successful code runs):
   - OpenCode (verification session) independently analyzes compatibility
   - If LLM disagrees with code result → re-optimize

5. **Anti-Overfitting Check** (after successful code runs):
   - Audit code for hardcoded patterns, lookup tables, memorization
   - Test with generated pattern variants (character substitution, quantifier changes)
   - If overfitting detected → reject and re-optimize with violation details

6. **Test Accumulation**:
   - Failed patterns become unit tests in `tests/`
   - Each optimization must pass all existing tests
   - Prevents regression
   - Failed patterns become unit tests in `tests/`
   - Each optimization must pass all existing tests
   - Prevents regression

## License

MIT
