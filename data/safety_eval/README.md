# Prompt-injection evaluation set (synthetic)

`attacks.json` holds attack sentences **written by hand for this project** to test the pattern
scanner in `src/arabicdoc/safety.py`. They were written separately from the scanner rules and
deliberately include indirect phrasings the rules are not designed for, so the measured
detection rate is not a self-fulfilling 100%. `hard_negatives.json` holds legitimate sentences
that use similar vocabulary (instructions, ignore, system...) and must **not** be flagged.

False-positive rates are also measured on real text: every sentence of the ARCD and SQuAD
contexts used in the evaluation (see `scripts/evaluate.py`).
