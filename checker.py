"""Conservative, offline claim checker for short factual policy answers."""

import argparse
import json
import math
import os
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from openrouter_verifier import VerificationError, verify_claims


SUPPORTED = "supported"
UNSUPPORTED = "unsupported"

# Split only clear sentence boundaries and independent coordinated assertions.
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+|[\r\n]+")
CONJUNCTION = re.compile(r",?\s+(?:and|but)\s+", re.IGNORECASE)
PREDICATE = re.compile(
    r"\b(?:is|are|was|were|can|cannot|may|must|will|shall|has|have|"
    r"receive[s]?|qualif(?:y|ies)|cost[s]?|start[s]?|include[s]?|"
    r"apply|applies|expire[s]?)\b", re.IGNORECASE
)
CONDITION = re.compile(r"\b(?:if|unless|when|provided|only|except)\b", re.IGNORECASE)
TOKEN = re.compile(r"\w+(?:[.,]\d+)?|[^\w\s]", re.UNICODE)

# Explicit, narrow paraphrase equivalences keep verification inspectable.
EQUIVALENCES = (
    (r"\b(?:at no additional charge|at no extra cost|free of charge)\b", "free"),
    (r"\b(?:is|are) permitted to\b", "may"),
    (r"\b(?:is|are) required to\b", "must"),
    (r"\bcan't\b", "cannot"),
    (r"\bcan not\b", "cannot"),
)
NEGATION = {"not", "never", "no", "cannot", "neither", "nor", "without"}
MODALITY = {"must", "may", "can", "cannot", "shall", "should", "will"}


@dataclass(frozen=True)
class Verdict:
    claim: str
    verdict: str
    evidence: str | None
    related_reference: str | None
    reason: str
    method: str = "deterministic"


def sentences(text: str) -> list[str]:
    return [part.strip() for part in SENTENCE_BOUNDARY.split(text) if part.strip()]


def extract_claims(answer: str) -> list[str]:
    claims = []
    for sentence in sentences(answer):
        if CONDITION.search(sentence):
            claims.append(sentence)
            continue
        remaining = sentence
        while True:
            boundary = next((match for match in CONJUNCTION.finditer(remaining)
                             if independent(remaining[:match.start()])
                             and independent(remaining[match.end():])), None)
            if boundary is None:
                claims.append(remaining.strip())
                break
            claims.append(remaining[:boundary.start()].strip())
            remaining = remaining[boundary.end():]
    return claims


def independent(text: str) -> bool:
    """Require words before a recognizable predicate (an approximate subject)."""
    match = PREDICATE.search(text)
    return bool(match and re.search(r"\w", text[:match.start()]))


def normalize(text: str) -> tuple[str, ...]:
    text = text.casefold().strip().rstrip(".").replace("’", "'")
    for pattern, equivalent in EQUIVALENCES:
        text = re.sub(pattern, equivalent, text)
    return tuple(TOKEN.findall(text))


class PolicyIndex:
    """Index sentences once and rank related evidence using cosine TF-IDF."""

    def __init__(self, reference: str):
        self.sentences = sentences(reference)
        self.keys = [normalize(sentence) for sentence in self.sentences]
        self.exact = {}
        counts = [Counter(key) for key in self.keys]
        frequencies = Counter(token for count in counts for token in count)
        self.idf = {token: math.log((1 + len(counts)) / (1 + freq)) + 1
                    for token, freq in frequencies.items()}
        self.vectors = [self.vector(count) for count in counts]
        for position, key in enumerate(self.keys):
            self.exact.setdefault(key, position)

    def vector(self, counts: Counter) -> dict[str, float]:
        weighted = {token: count * self.idf.get(token, 1.0)
                    for token, count in counts.items() if token.isalnum()}
        length = math.sqrt(sum(weight ** 2 for weight in weighted.values()))
        return {token: weight / length for token, weight in weighted.items()} if length else {}

    def nearest(self, key: tuple[str, ...]) -> int | None:
        query = self.vector(Counter(key))
        best_index, best_score = None, 0.0
        for index, vector in enumerate(self.vectors):
            score = sum(weight * vector.get(token, 0.0) for token, weight in query.items())
            if score > best_score:
                best_index, best_score = index, score
        # Require at least one nontrivial shared word for related evidence.
        stop_words = {"a", "an", "the", "is", "are", "of", "to", "in", "and", "for"}
        if best_index is not None:
            shared = set(query) & set(self.vectors[best_index]) - stop_words
            if shared:
                return best_index
        return None

    def candidates(self, key: tuple[str, ...]) -> dict[int, str]:
        if sum(len(sentence) for sentence in self.sentences) <= 12000:
            return dict(enumerate(self.sentences))
        query = self.vector(Counter(key))
        ranked = sorted(enumerate(self.vectors), key=lambda item: -sum(
            weight * item[1].get(token, 0.0) for token, weight in query.items()))
        return {index: self.sentences[index] for index, _ in ranked[:8]}


def explain_difference(claim: tuple[str, ...], reference: tuple[str, ...]) -> str:
    claim_numbers = [token for token in claim if any(char.isdigit() for char in token)]
    reference_numbers = [token for token in reference if any(char.isdigit() for char in token)]
    if claim_numbers != reference_numbers:
        return "Numerical details differ from the closest policy sentence."
    if (set(claim) & NEGATION) != (set(reference) & NEGATION):
        return "Negation differs from the closest policy sentence."
    if (set(claim) & MODALITY) != (set(reference) & MODALITY):
        return "Permission or obligation wording differs from the closest policy sentence."
    return "The closest policy sentence does not match all claim details in the same order."


def check(reference: str, answer: str, *, use_model: bool = True) -> list[Verdict]:
    """Return one verdict per extracted assertion, with original policy evidence."""
    if not reference.strip() or not answer.strip():
        raise ValueError("Reference and answer must both contain text.")
    policy = PolicyIndex(reference)
    results = []
    for claim in extract_claims(answer):
        key = normalize(claim)
        exact = policy.exact.get(key)
        if exact is not None and key:
            results.append(Verdict(claim, SUPPORTED, policy.sentences[exact], None,
                                   "Claim matches the normalized policy sentence."))
            continue
        nearby = policy.nearest(key)
        if nearby is None:
            results.append(Verdict(claim, UNSUPPORTED, None, None,
                                   "No relevant policy sentence was found."))
        else:
            results.append(Verdict(claim, UNSUPPORTED, None, policy.sentences[nearby],
                                   explain_difference(key, policy.keys[nearby])))
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip() if use_model else ""
    unresolved = {index: (result.claim, policy.candidates(normalize(result.claim)))
                  for index, result in enumerate(results)
                  if api_key and result.verdict == UNSUPPORTED}
    if unresolved:
        try:
            decisions = verify_claims(api_key, unresolved)
        except VerificationError as error:
            for index in unresolved:
                result = results[index]
                results[index] = Verdict(result.claim, result.verdict, result.evidence,
                                         result.related_reference, f"{result.reason} Fallback: {error}.",
                                         "deterministic_fallback")
        else:
            for index, (verdict, evidence, reason) in decisions.items():
                original = results[index]
                results[index] = Verdict(original.claim, verdict, evidence,
                                         original.related_reference if verdict == UNSUPPORTED else None,
                                         reason, "openrouter")
    return results


def load_examples() -> list[dict]:
    return json.loads(Path(__file__).with_name("examples.json").read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, help="UTF-8 reference text file")
    parser.add_argument("--answer", type=Path, help="UTF-8 AI answer text file")
    parser.add_argument("--demo", action="store_true", help="Run the three core examples")
    parser.add_argument("--offline", action="store_true", help="Disable optional OpenRouter verification")
    args = parser.parse_args()
    try:
        if args.demo and not (args.reference or args.answer):
            result = [{"name": case["name"], "results": [asdict(item) for item in
                       check(case["reference"], case["answer"], use_model=not args.offline)]}
                      for case in load_examples()[:3]]
        elif args.reference and args.answer and not args.demo:
            result = [asdict(item) for item in check(args.reference.read_text(encoding="utf-8"),
                                                    args.answer.read_text(encoding="utf-8"),
                                                    use_model=not args.offline)]
        else:
            parser.error("Use --demo or provide both --reference and --answer.")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
