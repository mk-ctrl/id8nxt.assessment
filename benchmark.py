"""Evaluate the checker against hand-labeled claims and a generated long policy."""

from itertools import zip_longest
from time import perf_counter

from checker import SUPPORTED, UNSUPPORTED, check, load_examples


def evaluate() -> None:
    comparisons = []
    for case in load_examples():
        actual = [result.verdict for result in check(case["reference"], case["answer"])]
        expected = case["expected"]
        comparisons.extend(zip_longest(expected, actual))
        status = "PASS" if actual == expected else "MISS"
        print(f"{status:4} {case['name']}: expected={expected}, actual={actual}")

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


def long_policy_check() -> None:
    policy = [f"Record {number} must be retained for 90 days." for number in range(1000)]
    policy[731] = "Refunds must be requested within 30 days of delivery."
    answer = "Refunds must be requested within 30 days of delivery. Refunds are free."
    start = perf_counter()
    results = check("\n".join(policy), answer)
    elapsed = perf_counter() - start
    assert [item.verdict for item in results] == [SUPPORTED, UNSUPPORTED]
    assert results[0].evidence == policy[731]
    print(f"\n1,000-line policy: both verdicts correct; supporting sentence found in {elapsed:.4f}s")


if __name__ == "__main__":
    evaluate()
    long_policy_check()
