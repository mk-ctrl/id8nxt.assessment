"""Evaluate the checker against hand-labeled claims and a generated long policy."""

import argparse
import os
from collections import Counter
from itertools import zip_longest
from time import perf_counter

from checker import SUPPORTED, UNSUPPORTED, check, load_examples


def evaluate(use_model: bool = False) -> None:
    comparisons = []
    methods = Counter()
    for case in load_examples():
        if use_model:
            print(f"Checking {case['name']}...", flush=True)
        started = perf_counter()
        results = check(case["reference"], case["answer"], use_model=use_model)
        methods.update(result.method for result in results)
        actual = [result.verdict for result in results]
        expected = case["expected"]
        comparisons.extend(zip_longest(expected, actual))
        status = "PASS" if actual == expected else "MISS"
        summary = f"{status:4} {case['name']}: expected={expected}, actual={actual}"
        if use_model:
            used = [result.method for result in results]
            summary += f"; methods={used}; elapsed={perf_counter() - started:.2f}s"
        print(summary, flush=True)
        if use_model:
            for result in results:
                if result.method == "deterministic_fallback":
                    print(f"     {result.reason}", flush=True)

    correct = sum(expected == actual for expected, actual in comparisons)
    negatives = sum(expected == UNSUPPORTED for expected, _ in comparisons)
    positives = sum(expected == SUPPORTED for expected, _ in comparisons)
    false_support = sum(expected == UNSUPPORTED and actual == SUPPORTED
                        for expected, actual in comparisons)
    true_support = sum(expected == SUPPORTED and actual == SUPPORTED
                       for expected, actual in comparisons)
    print(f"\nAccuracy: {correct}/{len(comparisons)} ({correct / len(comparisons):.1%})")
    print(f"False support rate: {false_support}/{negatives} ({false_support / negatives:.1%})")
    print(f"Supported claim recall: {true_support}/{positives} ({true_support / positives:.1%})")
    print(f"Verification methods: {dict(methods)}")


def long_policy_check() -> None:
    policy = [f"Record {number} must be retained for 90 days." for number in range(1000)]
    policy[731] = "Refunds must be requested within 30 days of delivery."
    answer = "Refunds must be requested within 30 days of delivery. Refunds are free."
    start = perf_counter()
    results = check("\n".join(policy), answer, use_model=False)
    elapsed = perf_counter() - start
    assert [item.verdict for item in results] == [SUPPORTED, UNSUPPORTED]
    assert results[0].evidence == policy[731]
    print(f"\n1,000-line policy: both verdicts correct; supporting sentence found in {elapsed:.4f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="store_true", help="Compare offline and OpenRouter-assisted results")
    args = parser.parse_args()
    evaluate()
    long_policy_check()
    if args.model:
        if not os.environ.get("OPENROUTER_API_KEY", "").strip():
            parser.error("Set OPENROUTER_API_KEY to run the model comparison.")
        print("\nOpenRouter-assisted evaluation:")
        evaluate(use_model=True)
