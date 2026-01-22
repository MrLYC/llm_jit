.PHONY: install run test lint format clean help dev check

help:
	@echo "LLM-JIT - Self-optimizing regex compatibility checker"
	@echo ""
	@echo "Usage:"
	@echo "  make install    Install dependencies"
	@echo "  make run        Start API server (port 5000)"
	@echo "  make dev        Start API server in development mode"
	@echo "  make test       Run tests"
	@echo "  make lint       Run linter"
	@echo "  make format     Format code"
	@echo "  make clean      Clean build artifacts"
	@echo "  make check      Run checker CLI example"
	@echo ""
	@echo "Examples:"
	@echo "  make check PATTERN_A='a+' PATTERN_B='a*'"

install:
	uv sync

run:
	uv run llm-jit-api

dev:
	uv run flask --app src.llm_jit.api:app run --debug --reload

test:
	uv run pytest tests/ -v

lint:
	uv run ruff check src/ tests/

format:
	uv run ruff format src/ tests/
	uv run ruff check --fix src/ tests/

clean:
	rm -rf .pytest_cache .ruff_cache __pycache__ .coverage htmlcov
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true

PATTERN_A ?= "a+"
PATTERN_B ?= "a*"
DATASET ?= 

check:
ifdef DATASET
	uv run llm-jit-check $(PATTERN_A) $(PATTERN_B) --dataset '$(DATASET)'
else
	uv run llm-jit-check $(PATTERN_A) $(PATTERN_B)
endif

api-test:
	@echo "Creating check task..."
	@curl -s -X POST http://localhost:5000/check \
		-H "Content-Type: application/json" \
		-d '{"pattern_a": "a+", "pattern_b": "a*"}' | python3 -m json.tool
	@echo ""
	@echo "Get source code..."
	@curl -s http://localhost:5000/source | python3 -c "import sys,json; print(json.load(sys.stdin)['source'][:500] + '...')"
