# Data set v2.1 – changelog

Derived from data set v2 (frozen 23.11.2026) on 07.12.2026. Same notes, same order, same texts and fields; only the gold class of the notes below changed (and with it `gold.abstain`). Each changed record carries `prov.ruling_v21` with the reason. Data set v2 stays unchanged, so results scored on it (paper v1.23 and v1.24) remain reproducible.

Basis: Blind second review of the 65 test notes on which the checker disagreed with the reference label, plus 15 random control notes (labelled from the note text only, by the written rubric, without seeing reference or checker labels): 19 disagreements with the reference, 0 among the controls.

Decided by: owner's delegate (the owner delegated this decision on 07.12.2026). Approved by the owner on 08.12.2026.

| id | set | family | v2 class | v2.1 class | reason |
|---|---|---|---|---|---|
| eu-01136 | unseen | PP08 | process_parameter_excursion | uncertain_review | the class-pair ruling of 23.11.2026 (excursion kept when 'the equipment [is] checked and fine') does not apply: its own condition is not met - press held for review, no check written; room RH also high. |
| eu-01142 | unseen | PP08 | process_parameter_excursion | uncertain_review | the class-pair ruling of 23.11.2026 (excursion kept when 'the equipment [is] checked and fine') does not apply: its own condition is not met - no cause named and no equipment check written (operating data 'available for engineering review'). |
| eu-01173 | unseen | PP10 | process_parameter_excursion | uncertain_review | the class-pair ruling of 23.11.2026 (excursion kept when 'the equipment [is] checked and fine') does not apply: its own condition is not met - no equipment check written. |
| eu-01176 | unseen | PP10 | process_parameter_excursion | uncertain_review | the class-pair ruling of 23.11.2026 (excursion kept when 'the equipment [is] checked and fine') does not apply: its own condition is not met - the note says 'Operators requested equipment review; no mechanical intervention made', no check written. |
| es-00977 | seen | PP02 | process_parameter_excursion | uncertain_review | Label error: the note says 'press force high, within spec, press OK', which contradicts a parameter excursion. |

Kept (contested, but set by a ruling written before the test results):

- MI24: family ruling of 23.11.2026 kept (20 notes, material_issue); the 12 notes naming a recently replaced sampling valve are reported as a sensitivity analysis (set to uncertain_review).
- eu-01138: kept process_parameter_excursion: no equipment check written, but the blind reviewer also gave an excursion (room RH is the single named suspect).
- eu-03461: note-level ruling of 23.11.2026 kept.
- es-02864: note-level ruling of 23.11.2026 kept.

Per-class counts and checksums: `MANIFEST.json`. The decision: `rulings.json`, key `2026-12-07`.
