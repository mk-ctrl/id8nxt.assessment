# Grounded or Not

A small, offline checker that evaluates an AI answer against a supplied policy and returns a verdict for each extracted claim. It works with plain text from any domain and uses only the Python standard library (Python 3.10 or newer).

## Run it

```sh
python checker.py --demo
```

The demo includes an entirely supported answer, an unsupported deadline and a mixed answer containing a supported return window and an unsupported shipping promise.

To evaluate your own UTF-8 text files:

```sh
python checker.py --reference policy.txt --answer answer.txt
```

Each JSON result includes the original claim, verdict, supporting policy sentence when available, nearby policy text if relevant, and a reason. An `unsupported` verdict means the checker could not establish the claim from the supplied policy. It may indicate missing evidence, contradictory details or a missed paraphrase.

## How it works

1. Extract claims from answer sentences and recognize simple independent clauses joined by `and` or `but`.
2. Split the policy into sentences and index normalized text. Normalization handles case, sentence-ending periods and a short list of explicit paraphrase equivalences.
3. Verify whether the normalized claim matches an indexed policy sentence in token order. This conservative rule preserves numbers, conditions, negation, modality and word order.
4. For unmatched claims, use TF-IDF cosine similarity to locate the closest related sentence. Report it separately from supporting evidence and describe the difference where possible.

The checker requires a matching sentence for a supported verdict. A high similarity score alone cannot justify a policy claim. This favors precision when the assistant makes a plausible but incorrect promise.

## Tests and evaluation

```sh
python -m unittest -v
python benchmark.py
```

The hand-labeled dataset contains 15 answer cases and 17 individual claims across returns, subscriptions, hospitality and other policies. It includes invalid numbers, removed conditions, negation, changes to permission and obligation, reversed roles, off-topic claims, mixed answers and valid paraphrases.

| Metric | Local result |
| --- | --- |
| Correct claim verdicts | 16/17 (94.1%) |
| False support rate | 0/10 (0%) |
| Supported claim recall | 6/7 (85.7%) |
| Generated 1,000-line policy | Both claims correct |

These results describe a small, intentionally constructed dataset. They are not a general estimate of performance on customer support traffic. The benchmark preserves the ground-truth label for a known paraphrase failure so it contributes to the measured error. The automated regression tests cover the other labeled cases, mixed claim boundaries and evidence, and basic input validation.

## Limitations and next step

The checker misses some valid paraphrases. For example, the policy `Guests must check out before noon.` supports the answer `Guests are required to depart before midday.`, but the checker returns unsupported. It also lacks coreference resolution and multi-sentence reasoning. Its sentence and clause segmentation is heuristic, so abbreviations, wrapped lines and complex coordinated claims may be split incorrectly or left together. Normalization may lose case-sensitive distinctions. It does not resolve conflicting policy sentences.

Given more time, I would evaluate a local natural-language inference model on a larger independent set of human-labeled policy claims. I would compare false support rate, support recall and run time against this deterministic baseline before changing the verification method.
