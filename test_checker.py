import unittest

from checker import SUPPORTED, UNSUPPORTED, check, load_examples


class CheckerTests(unittest.TestCase):
    def test_labeled_examples(self):
        for case in load_examples():
            if case.get("known_limitation"):
                continue
            with self.subTest(case=case["name"]):
                results = check(case["reference"], case["answer"])
                self.assertEqual([result.verdict for result in results], case["expected"])
                for result in results:
                    if result.verdict == SUPPORTED:
                        self.assertIn(result.evidence, case["reference"])
                    else:
                        self.assertIsNone(result.evidence)

    def test_mixed_answer_preserves_claims_and_cites_original_evidence(self):
        reference = "Returns are accepted within 30 days."
        results = check(reference, "Returns are accepted within 30 days, and shipping is free.")
        self.assertEqual([result.claim for result in results],
                         ["Returns are accepted within 30 days", "shipping is free."])
        self.assertEqual([result.verdict for result in results], [SUPPORTED, UNSUPPORTED])
        self.assertEqual(results[0].evidence, reference)
        self.assertIsNone(results[1].evidence)

    def test_conditional_claim_and_empty_input(self):
        reference = "Refunds are available only if the item is defective."
        self.assertEqual(check(reference, "Refunds are available.")[0].verdict, UNSUPPORTED)
        with self.assertRaises(ValueError):
            check("", "Refunds are available.")


if __name__ == "__main__":
    unittest.main()
