# Grounded or Not

A small checker that evaluates an AI answer against a supplied policy and returns a verdict for each extracted claim. It runs offline by default, supports optional model-assisted verification, and uses only the Python standard library (Python 3.10 or newer).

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

## Optional semantic verification

With an `OPENROUTER_API_KEY` environment variable, the checker automatically sends claims that could not be verified locally to OpenRouter's [free model router](https://openrouter.ai/openrouter/free). Create a key from your own OpenRouter account and set it in your shell environment. The request uses the free router exclusively and is subject to its availability and rate limits.

PowerShell (the prompt masks the key):

```powershell
$env:OPENROUTER_API_KEY = Read-Host 'OpenRouter API key' -MaskInput
python checker.py --demo
python benchmark.py --model
```

On Bash-compatible shells:

```bash
read -rs -p 'OpenRouter API key: ' OPENROUTER_API_KEY; export OPENROUTER_API_KEY
python checker.py --demo
python benchmark.py --model
```

Without a key, the CLI continues to run entirely offline. Use `--offline` to disable model verification even when a key is configured. The checker sends unmatched claims and candidate policy sentences to OpenRouter when enabled. For small references it includes all sentences, and for larger references it retrieves up to eight per claim using TF-IDF. Supported model decisions must cite a valid candidate sentence ID, and the checker resolves that ID back to the source text. On timeouts, API failures or invalid responses it keeps the deterministic verdicts.

The `method` output field identifies `deterministic`, `openrouter`, or `deterministic_fallback` judgments. Keys are read from the environment and do not belong in the repository.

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

These results describe a small, intentionally constructed dataset. They are not a general estimate of performance on customer support traffic. The benchmark preserves the ground-truth label for a known paraphrase failure so it contributes to the measured error. The automated regression tests cover the other labeled cases, mixed claim boundaries and evidence, basic input validation, and mocked model responses (valid support, invalid citation and timeout fallback).

`python benchmark.py --model` compares the offline baseline and model-assisted checker, reporting the verification method and elapsed time for each case.

| Metric | Offline | OpenRouter-assisted (one live run) |
| --- | --- | --- |
| Correct verdicts | 16/17 | 16/17 |
| False support rate | 0/10 | 0/10 |
| Supported claim recall | 6/7 | 6/7 |
| Verification methods | 17 deterministic | 6 deterministic, 10 OpenRouter, 1 fallback |

The live run used a configured OpenRouter key and produced the same accuracy as the offline baseline. The broad paraphrase remained unsupported, and one remote verification fell back to the local rule. On this run, the model did not improve aggregate accuracy and added latency.

A separate live retry of the broad paraphrase returned `supported` through OpenRouter, citing the original checkout deadline. This demonstrates the potential benefit of semantic verification while keeping the original full-run score of 16/17. The reason for the original fallback was not recorded, and the model route may vary. A valid citation ID establishes provenance but does not independently prove semantic support.

## Limitations and next step

The checker misses some valid paraphrases. For example, the policy `Guests must check out before noon.` supports the answer `Guests are required to depart before midday.`, but the checker returns unsupported. It also lacks coreference resolution and multi-sentence reasoning. Its sentence and clause segmentation is heuristic, so abbreviations, wrapped lines and complex coordinated claims may be split incorrectly or left together. Normalization may lose case-sensitive distinctions. It does not resolve conflicting policy sentences.

Given more time, I would evaluate a fixed local natural-language inference model on a larger independent set of human-labeled policy claims. I would compare false support rate, support recall and run time against both the deterministic baseline and the optional OpenRouter route.
