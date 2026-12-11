# 2026-AIRI-01 · Task-specific fine-tuning of a small AI model for GMP deviation triage

*Effects of LoRA fine-tuning and switchable AI quality controls on classification performance and data integrity*
(Experiment 2 of the pharma|40 virtual factory)

**Status:** working paper, not peer reviewed · **Author:** Alessandro Cancemi · **Licence:** CC BY 4.0

## Abstract

Artificial intelligence is now being adopted across industries, and many companies have begun trials of their own. In pharmaceutical manufacturing and other GxP-regulated environments, where and how it can be used is still under discussion. Beyond that discussion, two movements stand out: models run on site, for data protection and cost, and small models specialised on one narrow task instead of large general ones. This exploratory study asks whether a small open model that a plant could host itself can be trained for one such task: triaging free-text deviation notes. Before validation can even be discussed, one has to understand what moves the two errors that matter: a wrong class, and an invented value that is not in the note.

We generated 4,286 synthetic notes whose labels come from code, not from a model, and tested Qwen3-8B on notes from causes it had never seen, step by step: bare, with examples, with quality controls in deterministic code and in further model calls, and with a LoRA adapter.

The bare model reached 86.7 % macro-F1 and invented a value in 36.2 % of answers. With the controls, no invented value was found. The adapter, trained in 20 minutes, raised macro-F1 to 97.8 %, on par with a hosted reference model. Training improved the class and code controls removed the invented values; neither replaced the other. The data is synthetic, and review by people, real plant notes and validation are still pending.

## Contents

| Path | What |
|---|---|
| `paper/` | the article: `Cancemi_2026_Task-specific-fine-tuning-of-a-small-AI-model-for-GMP-deviation-triage.pdf` (15 pages) and its HTML source (`experiment-2.html`) with `paper.css` and the figures; [`paper.md`](paper/paper.md), the same article as Markdown for people and AI agents (tables as text, figures linked) |
| `data/v2.1/` | data set v2.1, used from article v1.25 on (5 test labels corrected on 07.12.2026, `CHANGELOG.md`), see below |
| `data/*.jsonl`, `data/MANIFEST.json` | data set v2 (frozen 23.11.2026), used up to article v1.24; unchanged |
| `data/rulings.json` | the owner rulings that settled checker disagreements (23.11.2026) and the label decision of 07.12.2026 |
| `CITATION.cff` | citation |

Not published: the data generator, prompts, runner, scorer, run outputs and the trained adapters. They are
available on request.

## Data set v2.1 (current) and v2

Synthetic shift notes about deviations in a fictional oral-solid-dose plant. Equipment, batches and times are
invented. The notes were written by language models from simulated causes; the label is the generator's reference label for the simulated
cause, checked by an independent model, disagreements settled by rules of the author (`data/rulings.json`). Label quality is
discussed in the article (§2.2).

**Which version.** `data/v2.1/` is current. It holds the same notes as v2 with the gold class of five test notes
changed to `uncertain_review` after a blind second review of the 65 disputed test labels plus 15 controls (by a
language model; 19 disagreements, 0 on the controls): four unseen notes whose ruling did not meet its own condition
and one seen note that contradicts its label. Each changed record carries `prov.ruling_v21`; the list is in
`data/v2.1/CHANGELOG.md`. The files directly under `data/` are data set v2, kept unchanged so that article
versions up to 1.24 stay reproducible.

| File | Records | Cause families | Use |
|---|---:|---:|---|
| `train.jsonl` | 2,756 | 90 | training |
| `dev.jsonl` | 270 | 15 | development |
| `eval_unseen.jsonl` | 900 | 45 | test, families not in training |
| `eval_seen.jsonl` | 360 | from training | test, families seen in training, notes written by other models |

`MANIFEST.json` (one per version) holds record counts, class and writer counts and the SHA-256 checksum of every file.
Train and dev notes come from open-weight models over APIs; the test notes were written by commercial chat models
that took no part in the training data. They are published for evaluation; their providers' terms may restrict
using them to train other models.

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
| `prov` | provenance: writer model, checker model and its class, attempts, rulings (`ruling`; in v2.1 also `ruling_v21`) |

Check the files: `sha256sum data/v2.1/*.jsonl` (or `data/*.jsonl` for v2) and compare with the `MANIFEST.json` beside them.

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
- Article v1.23 – 03.12.2026, after a second critical review before publication: results tied to the set-up that produced them (adapter with candidate constraints, full controls, the adapter alone with an interval that includes zero); the comparison with the hosted reference stated as "neither better nor equivalent shown"; new paragraph on accuracy and error types (empty and wrong-but-present batch values); S4 and S5 described as code with a possible model call; "self-hosted on a rented GPU"; reference labels instead of truth; regulatory section updated (EMA workshop 2026, Annex 22 still a draft); limitations extended; subtitle "classification performance". Numbers of the experiment unchanged.
- Markdown version `paper/paper.md` of article v1.23 – 03.12.2026, generated from the HTML with `scripts/paper_md.py`; the PDF stays the version of record.
- Article v1.24 – 07.12.2026, after an audit of the published data: the comparison with the hosted reference is stated as "on par"; new sensitivity analysis (§3.4, last row of Table 7, §4.10): the +1.4-point difference on unseen families comes entirely from family MI24, whose 20 labels the independent checker disputed and an owner ruling kept – without it +0.0 (95 % CI −1.9 to +2.2); on seen families +2.7 instead of +3.9 without the 15 disputed notes; the training gain over the prompted set-up holds (+3.0 without MI24). Abstract, §4.4 and Conclusion reworded to match; `paper.md` regenerated. Labels, data set and runs unchanged.
- Data set v2.1 – 07.12.2026: v2 with the gold class of five test notes corrected to `uncertain_review` (eu-01136, eu-01142, eu-01173, eu-01176, es-00977) after a blind second review; `data/v2.1/` with MANIFEST and CHANGELOG; v2 kept. The owner rulings are published as `data/rulings.json`.
- Article v1.25 – 07.12.2026: every test result scored on data set v2.1, from the unchanged model outputs (no model was run again). §2.2 states how the 66 rulings were made (all kept the generator's label, most applied by family or class-pair rule), the blind second review and the five corrections. Unseen families: T1 97.8 % (was 98.2), hosted reference 96.6 % (was 96.8), T1 − R +1.2 (95 % CI −1.6 to +5.1), T1 − M4 +3.7 (+1.5 to +6.9). New sensitivity analysis instead of the v1.24 row: with the 12 MI24 notes that name a recently replaced sampling valve labelled `uncertain_review`, T1 − R is −1.0 (−3.5 to +1.3) and T1 − M4 +3.1 (+1.4 to +5.8) – the ordering against the hosted reference depends on that ruling, the training gain does not. Classifier and cascades, Tables 7–9, Figures 3–5, abstract and conclusion updated; version note added; `paper.md` regenerated.
- Article v1.26 – 11.12.2026: header with the new pharma|40 logo, its subtitle now "Virtual Research Factory" (as wide as the word mark). Text, figures, tables and numbers unchanged (dates as in v1.25); `paper.md` regenerated.
- Article v1.27 – 11.12.2026: shorter abstract in three paragraphs without the Background/Methods/Results/Conclusion headings: context (adoption of AI, models run on site, small specialised models), research question, method in one sentence, main results. Body, figures, tables and numbers unchanged; `paper.md` regenerated.
- Article v1.28 – 11.12.2026: front matter in three columns – author, research ID, date of this version and reviewer (none yet) on the left, abstract in the centre, keywords and the QR code to the repository on the right; the data note moved out of the side column (it stays in the data-availability note at the end). Text, figures, tables and numbers unchanged; `paper.md` regenerated.
