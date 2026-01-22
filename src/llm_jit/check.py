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

    Purpose:
        Determine if pattern A is compatible with pattern B, where compatibility means
        every string matched by A is also matched by B (A ⊆ B).

    Implementation:
        This class will be optimized by OpenCode at runtime.
        Initially raises NotImplementedError to trigger the self-optimization flow.

    Usage:
        checker = Checker()
        result = checker.run("a+", "a*")
        # result.is_compatible will be True
    """

    def run(self, pattern_a: str, pattern_b: str) -> CheckResult:
        """
        Check if pattern_a is compatible with pattern_b.

        This method is initially unimplemented and will raise NotImplementedError.
        OpenCode will implement this method at runtime when the first check fails.

        Args:
            pattern_a: The regex pattern that should be a subset
            pattern_b: The regex pattern that should be a superset

        Returns:
            CheckResult with is_compatible boolean indicating if A ⊆ B

        Raises:
            NotImplementedError: Until OpenCode implements this method
        """
        raise NotImplementedError(
            "Checker.run() is not implemented yet. "
            "OpenCode will implement this method at runtime."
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
