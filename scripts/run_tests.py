#!/usr/bin/env python3
"""Discover and run all unittest modules under ``tests/`` with dynamic count reporting."""

import argparse
import glob
import os
import sys
import unittest

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(BASE_DIR, "src")
TESTS_DIR = os.path.join(BASE_DIR, "tests")

for p in (SRC_DIR, os.path.join(SRC_DIR, "kannada_tigalari_converter")):
    if p not in sys.path:
        sys.path.insert(0, p)


def _write_step_summary(summary_path: str, module_count: int, result: unittest.TestResult) -> None:
    ran = result.testsRun
    failures = len(result.failures)
    errors = len(result.errors)
    skipped = len(result.skipped)
    passed = ran - failures - errors - skipped
    lines = [
        "### Discovered Test Suite Results",
        "",
        "| Metric | Count |",
        "| :--- | ---: |",
        f"| Test Modules Discovered | {module_count} |",
        f"| Tests Executed (`testsRun`) | {ran} |",
        f"| Passed | {passed} |",
        f"| Skipped | {skipped} |",
        f"| Failures | {failures} |",
        f"| Errors | {errors} |",
        "",
    ]
    if result.skipped:
        lines.append("#### Skipped Tests")
        for test_case, reason in result.skipped:
            lines.append(f"- `{test_case}`: {reason}")
        lines.append("")
    with open(summary_path, "a", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run discovered Tulu Translator unit & regression tests.")
    parser.add_argument(
        "--fail-on-skip",
        action="store_true",
        default=os.environ.get("TULU_FAIL_ON_SKIP", "") in ("1", "true", "TRUE", "yes"),
        help="Fail with non-zero exit code if any test is skipped (enforced in CI).",
    )
    args = parser.parse_args()

    module_count = len(glob.glob(os.path.join(TESTS_DIR, "test_*.py")))
    loader = unittest.TestLoader()
    suite = loader.discover(start_dir=TESTS_DIR, pattern="test_*.py")
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    skipped_count = len(result.skipped)
    print(
        f"\n[Summary] Modules={module_count} | Ran={result.testsRun} | "
        f"Failures={len(result.failures)} | Errors={len(result.errors)} | Skipped={skipped_count}"
    )

    step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if step_summary:
        _write_step_summary(step_summary, module_count, result)

    if not result.wasSuccessful():
        sys.exit(1)
    if args.fail_on_skip and skipped_count > 0:
        print(
            f"[ERROR] --fail-on-skip rejected {skipped_count} skipped test(s). Install missing dependencies.",
            file=sys.stderr,
        )
        sys.exit(2)
    sys.exit(0)


if __name__ == "__main__":
    main()
