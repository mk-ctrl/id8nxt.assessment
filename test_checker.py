import unittest
import json
from io import BytesIO
from unittest.mock import patch

from checker import SUPPORTED, UNSUPPORTED, check, load_examples


class CheckerTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict("os.environ", {"OPENROUTER_API_KEY": ""})
        environment.start()
        self.addCleanup(environment.stop)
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

    def test_optional_model_and_failure_fallback(self):
        reference = "Guests must check out before noon."
        answer = "Guests are required to depart before midday."
        payload = {"decisions": [{"claim_id": 0, "verdict": SUPPORTED,
                                 "evidence_id": 0, "reason": "Equivalent checkout deadline."}]}
        def response(data):
            return BytesIO(json.dumps({"choices": [{"message": {"content": json.dumps(data)}}]}).encode())

        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"}), \
                patch("openrouter_verifier.urlopen", return_value=response(payload)) as request:
            result = check(reference, answer)[0]
            self.assertEqual((result.verdict, result.evidence, result.method),
                             (SUPPORTED, reference, "openrouter"))
            request.assert_called_once()
            self.assertEqual(check(reference, answer, use_model=False)[0].method, "deterministic")

        payload["decisions"][0]["evidence_id"] = 999
        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"}), \
                patch("openrouter_verifier.urlopen", return_value=response(payload)):
            result = check(reference, answer)[0]
            self.assertEqual((result.verdict, result.evidence, result.method),
                             (UNSUPPORTED, None, "deterministic_fallback"))
            self.assertIn("invalid verification response", result.reason)

        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"}), \
                patch("openrouter_verifier.urlopen", side_effect=TimeoutError):
            result = check(reference, answer)[0]
            self.assertEqual(result.method, "deterministic_fallback")
            self.assertIn("request timed out", result.reason)


if __name__ == "__main__":
    unittest.main()
