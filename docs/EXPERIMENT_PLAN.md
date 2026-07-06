# Experiment Plan

This is the concrete set of experiments to run once data collection is
working end to end. The underlying question throughout: **can a passive
observer who only sees encrypted traffic metadata tell which LLM produced
a response, and how robust is that ability to changes in generation
settings and to how much of the traffic they can see?**

## 0. Sanity check

Before running a real collection, do this once:

- `python3 collector/main.py --smoke-test` — runs one tiny CPU model
  (`sshleifer/tiny-gpt2`) through a couple of sessions at one temperature,
  no GPU required. Confirms Docker, the TLS cert, the tcpdump sidecar, and
  the client all work on your machine.
- `python3 collector/main.py --dry-run --model <real model id>` — confirm
  the planned run size looks right (categories x sessions x temperatures x
  repeats) before committing to it.
- After either run, confirm `.pcap` files appear in `captures/` and are
  non-empty, and that `features/build_dataset.py` parses them and reports
  plausible packet counts (dozens to low hundreds per session, not 0 or 1).

Note that each real model needs its own run of `collector/main.py --model
<id>` (see README setup steps 1-3) — captures accumulate across runs, so
you build up the multi-model dataset by running the collector once per
candidate model. A reasonable `REPEATS` for the real runs is 5-10 (more
stable accuracy numbers than the default of 3, if your time budget allows).

## 1. Baseline model-fingerprinting accuracy

Collect at least 2-3 different models (rerun `collector/main.py --model
<id>` for each), build the dataset, then:

```bash
python3 classify/train_classifier.py
```

Report: accuracy, macro-F1, number of sessions, number of models. This is
your headline number — how well can the model be identified from traffic
alone, with all features and settings pooled together.

## 2. Effect of temperature

```bash
python3 classify/train_classifier.py --sweep-temperature
```

Questions to answer:
- Does accuracy change meaningfully across temperatures? In which
  direction (does higher temperature — more random sampling — make the
  model *harder* or *easier* to fingerprint)?
- Is the effect consistent across all of the models you collected, or does
  one model's traffic become confusable with another's at a particular
  temperature?
  (Look at which pairs of models get confused — you can extend
  `train_classifier.py` to print a confusion matrix if this is unclear
  from accuracy alone.)

## 3. Effect of feature set

```bash
python3 classify/train_classifier.py --sweep-features
```

Questions to answer:
- Which single feature group (`size`, `timing`, `burst`, `dir`) carries
  the most signal on its own?
- Does combining groups help, or does one group dominate (i.e. adding
  more features doesn't improve accuracy much beyond the best single
  group)?
- Is this consistent with what you'd expect from how LLMs generate text
  (token-by-token streaming should make *timing* especially informative
  — does the data bear that out)?

## 4. Single-turn vs. multi-turn

```bash
python3 classify/train_classifier.py --sweep-turns
```

Questions to answer:
- Is model identity easier or harder to recover from multi-turn sessions
  than single-turn ones? (Multi-turn sessions are longer and contain more
  independent generation bursts — more signal, but also more context
  variability.)
- Does the *first* turn of a multi-turn session look different from a
  matched single-turn session with the same prompt content, or from later
  turns in the same conversation? (This requires slicing `dataset.csv`
  yourself by `session_idx`/turn position — not built into
  `train_classifier.py` by default, a good extension if you have time.)

## 5. Putting it together

Produce one summary table or plot with three axes: temperature (rows),
feature set (columns), and turn count (a third grouping, e.g. two separate
tables for single-turn and multi-turn). Write up 3-5 sentences on what
combination of conditions makes the model easiest/hardest to fingerprint,
and why you think that is, grounded in what you know about how the
features are computed.

## Stretch goals (if time allows)

- Collect a 4th and 5th model from a different model family (one more run
  of `collector/main.py --model <id>` each) — does accuracy hold up as the
  candidate set grows?
- Extend `pcap_to_features.py` with a first-N-packet-sizes feature (a
  fixed-length vector of the first 10-20 packet sizes) and compare against
  the aggregated statistics used here.
- Extend `train_classifier.py` to print a confusion matrix (per-model
  precision/recall) instead of just overall accuracy — this usually
  explains *why* accuracy moves the way it does across conditions.
