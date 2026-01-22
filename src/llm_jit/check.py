#!/usr/bin/env python3
import argparse
import json
import sys
from dataclasses import dataclass


# ============================================================================
# OPENCODE OPTIMIZATION ZONE - START
# OpenCode may only modify code WITHIN this zone (the Checker class).
# All implementation logic must be encapsulated as Checker class members.
# Do NOT add module-level functions or classes outside this zone.
# ============================================================================


@dataclass
class CheckResult:
    is_compatible: bool


class Checker:
    """
    Regex compatibility checker.

    Compatibility: Pattern A is compatible with Pattern B if and only if
    the set of strings matched by A is a subset of strings matched by B.

    This class will be optimized by OpenCode at runtime.
    """

    def run(self, pattern_a: str, pattern_b: str) -> CheckResult:
        """
        Check if pattern_a is compatible with pattern_b.

        Args:
            pattern_a: The regex pattern that should be a subset
            pattern_b: The regex pattern that should be a superset

        Returns:
            CheckResult with compatibility status (is_compatible=True if A ⊆ B)

        Raises:
            NotImplementedError: Default implementation - OpenCode will provide actual logic
        """
        raise NotImplementedError(
            "Checker.run() is not implemented. OpenCode will optimize this method."
        )


# ============================================================================
# OPENCODE OPTIMIZATION ZONE - END
# ============================================================================


def parse_args(args: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check regex pattern compatibility (A is subset of B)"
    )
    parser.add_argument("pattern_a", help="First regex pattern (should be subset)")
    parser.add_argument("pattern_b", help="Second regex pattern (should be superset)")
    return parser.parse_args(args)


def main(args: list[str] | None = None) -> int:
    parsed = parse_args(args)

    checker = Checker()
    result = checker.run(parsed.pattern_a, parsed.pattern_b)

    output = {
        "is_compatible": result.is_compatible,
        "pattern_a": parsed.pattern_a,
        "pattern_b": parsed.pattern_b,
    }

    print(json.dumps(output))
    return 0


if __name__ == "__main__":
    sys.exit(main())
