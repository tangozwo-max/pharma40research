# 2026-AIRI-01 · Task-specific fine-tuning of a small AI model for GMP deviation triage

*Effects of LoRA fine-tuning and switchable AI quality controls on classification accuracy and data integrity*
(Experiment 2 of the pharma|40 virtual factory)

**Status:** working paper, not peer reviewed · **Author:** Alessandro Cancemi · **Licence:** CC BY 4.0

## Abstract

Shift staff describe deviations in short free-text notes; turning a note into a structured triage record
(class, equipment, batch, time, evidence) is a narrow, repetitive task a language model could prepare for a human
reviewer. Two errors matter: a wrong class and an invented value, which in GMP terms is a data-integrity failure.
On a synthetic, generator-labelled data set of 4,286 notes from 150 cause families, five switchable AI quality controls (AiQC)
around one small open-weight model (Qwen3-8B) and LoRA fine-tuning were tested. Code-side grounding removed invented
values (21.1 % to 0.0 %) without loss of classification; a LoRA adapter trained for 20 minutes raised macro-F1 on
unseen cause families from 94.3 % to 98.2 %, not worse than a large hosted reference model on
unseen families (+1.4 points, not significant) and better on seen families (+3.9). Classification and grounding
are separate problems with separate remedies: training decides the class, code decides whether the values are true.
Results are on synthetic data and await confirmation on real plant notes.

## Contents

| Path | What |
|---|---|
| `paper/` | the article: `Cancemi_2026_Task-specific-fine-tuning-of-a-small-AI-model-for-GMP-deviation-triage.pdf` (12 pages) and its HTML source (`experiment-2.html`) with `paper.css` and the figures |
| `data/` | data set v2 as used in the article (frozen 23.11.2026), see below |
| `CITATION.cff` | citation |

Not published: the data generator, prompts, runner, scorer, run outputs and the trained adapters. They are
available on request.

## Data set v2

Synthetic shift notes about deviations in a fictional oral-solid-dose plant. Equipment, batches and times are
invented. The notes were written by language models from simulated causes; the label is the simulated cause
(generator truth), checked by an independent model, disagreements settled by rules of the author. Label quality is
discussed in the article.

| File | Records | Cause families | Use |
|---|---:|---:|---|
| `train.jsonl` | 2,756 | 90 | training |
| `dev.jsonl` | 270 | 15 | development |
| `eval_unseen.jsonl` | 900 | 45 | test, families not in training |
| `eval_seen.jsonl` | 360 | from training | test, families seen in training, notes written by other models |

`MANIFEST.json` holds record counts, class and writer counts and the SHA-256 checksum of every file.
Train and dev notes come from open-weight models over APIs; the test notes were written by commercial chat models
that took no part in the training data.

One JSON object per line:

| Field | Meaning |
|---|---|
| `id`, `split` | record id and split |
| `family`, `subtype` | cause family (e.g. `EF06`) and optional subtype |
| `style` | writing style: `formal`, `handover`, `sloppy`, `ebr`, `de` (German) |
| `text` | the note |
| `gold.class` | `equipment_failure`, `process_parameter_excursion`, `material_issue`, `documentation_error` or `uncertain_review` |
| `gold.equipment_id`, `gold.batch_id`, `gold.timestamp` | values stated in the note, or `null` |
| `gold.evidence` | quotes from the note that support the class |
| `gold.abstain` | `true` when the note does not allow a class (route to human review) |
| `meta.time_mode`, `meta.red_herring` | how the time is written; a misleading detail planted in the note |
| `prov` | provenance: writer model, checker model and its class, attempts, rulings |

Check the files: `sha256sum data/*.jsonl` and compare with `MANIFEST.json`.

## Versions

- Data set v2, frozen 23.11.2026 – published 24.11.2026.
- Article v1.4 – published 24.11.2026 (earlier versions 1.0–1.3 were internal drafts).
- Article v1.5 – 24.11.2026, after a critical review: pre-study moved into section 2.4, figures renumbered, wording of the comparison with the hosted reference model sharpened.
- Article v1.6 – 24.11.2026: layout and proofreading; headline numbers unchanged.
- Article v1.7 – 26.11.2026: classifier arm added (DeBERTa-v3-base trained on the same notes; threshold pre-registered on dev before one prediction of the test sets): new sections 3.6 and 4.8, Table 8, abstract and conclusion extended; earlier tables 8–9 are now 9–10. Earlier results unchanged.
- Article v1.8 – 26.11.2026: new layout (header with the pharma|40 logo and pharma40.de, author, history and keywords in a left column beside the abstract, footer with page numbers, in-text citations linked to the reference list); content as v1.7.
- Article v1.9 – 26.11.2026: layout v3 (series "Artificial Intelligence in Regulated Industries", research number 2026-AIRI-01, QR code to this article, ruled footer); content as v1.7.
- Article v1.10 – 27.11.2026, after a critical review before publication: the pre-registered primary cascade (adapter with S1+S2+S4+S5, −2.9 points) reported correctly; claims on writer style, repeatability at temperature 0, adapter rank and the comparison with the hosted reference toned down to what the data show; new section 4.9 on the draft EU GMP Annex 22; limitations extended; Table 7 header fixed. Numbers of the experiment unchanged.
- Article v1.11 – 27.11.2026: Figure 1 split into the pre-study comparison and the Qwen3-8B paired differences, fixed colour limits (also in Figure 3), titles "Pre-study" and "Main study"; new Figure 4 for the classifier (section 3.6, now "Added analysis"); section 2.3 with a worked macro-F1 example, an example of an invented value and a plain sentence on the confidence intervals; Table 10 marks throughput and prices as approximate; Conclusion with four findings and a more cautious opening; Outlook opening reworded. Numbers of the experiment unchanged.
- Article v1.12 – 27.11.2026: figures show the levers of every set-up (examples, schema, LoRA, code blocks); the pre-study comparison (Figure 1, bottom) reads right = better for both measures; section 2.4 explains what the pre-study's LoRA result means and how the main study answered it. Numbers of the experiment unchanged.
- Article v1.13 – 27.11.2026: the switchable steps around the model are called AI quality controls (AiQC), deterministic (D-AiQC) or probabilistic (P-AiQC), apart from training in the weights (Table 3 with a type column); section 4.3 rewritten as "What training changes, and what it does not" with a new Figure 5 (every adapter against the same model without it, both measures; an indication of a further gain on unseen causes marked as such); figures name only the model and label both marks of every row; research ID 2026-AIRI-01 and one date in the side column. Numbers of the experiment unchanged.
- Article v1.14 – 27.11.2026: shorter abstract (about 400 instead of 662 words, larger type) whose background gives the motivation – the triage use case and why a small model on own hardware; fourth research question (does a small model on own hardware reach a hosted model on the same notes). Numbers unchanged.
- Article v1.15 – 27.11.2026: abstract background states the aim directly; abstract conclusion leads with the main finding (within the study's limits, a small model on own hardware reached the level of a hosted reference, with training for the class and deterministic controls for the values). Numbers unchanged.
- Article v1.16 – 27.11.2026: short IDs for every set-up in all tables and figures (pre-study B1, B2, D1–D3; main study M1–M5, T1, T2, R, Z); pre-study figure with model sizes and the Qwen3-8B set-ups against the bare model; uneven schema use in the pre-study stated; classifier figure redrawn as side study (no gain over the best model, useful as a check). Numbers of the experiment unchanged.
- Article v1.17 – 01.12.2026: logo of the Rabbit Hole Society (therabbitholesociety.org) added to the header above the pharma|40 logo. Text, figures, tables and numbers unchanged (date of publication as in v1.16).
- Article v1.18 – 01.12.2026: new header – the Rabbit Hole Society (Research) as publisher on the left, the pharma|40 virtual factory series with its cover on the right. Text, figures, tables and numbers unchanged (date of publication as in v1.16).
- Article v1.19 – 01.12.2026: header refined (logo of the Rabbit Hole Society larger and in its original proportions, series cover over the full height, plain address). Text, figures, tables and numbers unchanged (date of publication as in v1.16).
- Article v1.20 – 01.12.2026: header refined (Rabbit Hole Society in its own white box, circle above the name; hairline beside the series cover). Text, figures, tables and numbers unchanged (date of publication as in v1.16).
- Article v1.21 – 01.12.2026: official square logo of the Rabbit Hole Society in the header. Text, figures, tables and numbers unchanged (date of publication as in v1.16).
- Article v1.22 – 01.12.2026: logo in the header 15 % smaller. Text, figures, tables and numbers unchanged (date of publication as in v1.16).
