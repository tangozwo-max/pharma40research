# Task-specific fine-tuning of a small AI model for GMP deviation triage

**Research experiment**

*Effects of LoRA fine-tuning and switchable AI quality controls on classification performance and data integrity*

- **Author:** Alessandro Cancemi
- **Research ID:** 2026-AIRI-01
- **Published:** 27 November 2026 · Version 1.25 (revised 7 December 2026)
- **Keywords:** small language models; LoRA; structured extraction; grounding; data integrity; GMP; deviation management; ablation; cluster bootstrap
- Article and data set v2.1 (v2 kept): github.com/tangozwo-max/pharma40research, folder `papers/2026-01-deviation-triage-small-model/` (text and data CC BY 4.0). Code and run outputs available on request.

> Markdown version of the article, for people and AI agents. The PDF ([Cancemi_2026_Task-specific-fine-tuning-of-a-small-AI-model-for-GMP-deviation-triage.pdf](Cancemi_2026_Task-specific-fine-tuning-of-a-small-AI-model-for-GMP-deviation-triage.pdf)) is the version of record; tables and figures here follow it, the layout does not. Generated from `experiment-2.html` with `scripts/paper_md.py`.

## Abstract

**Background.** In pharmaceutical manufacturing, free-text deviation notes must be triaged: class, equipment, batch, time and the words that support them. The task is narrow and repetitive, with high demands on correctness – which invites a language model that prepares the record for a human reviewer. Two errors matter: a wrong class, and an *invented value* – an identifier, time or quote that is not in the note, a potential data-integrity risk under Good Manufacturing Practice (GMP). This exploratory study evaluates how far the performance of a small open model that a plant could host itself can be raised, and which levers change it; a model run on site keeps the data in the plant, keeps its validated version fixed and can be trained on the plant's own cases.

**Methods.** On a synthetic, generator-labelled data set of 4,286 notes from 150 cause families, we evaluated one small open-weight model (Qwen3-8B), self-hosted on a rented GPU, with five switchable AI quality controls (AiQC) – deterministic code (D-AiQC), further model calls (P-AiQC) or both – and with LoRA fine-tuning in the pipeline input format. Labels are the generator's synthetic reference labels. Test sets held 900 notes from unseen and 360 from seen families; confidence intervals resample whole families. A hosted reference model and a fine-tuned conventional classifier (DeBERTa-v3-base) served as comparisons.

**Results.** The bare model reached 86.7 % macro-F1 on unseen families and invented a value in 36.2 % of answers; ten examples raised macro-F1 to 94.1 % but left 21.1 % invented values. With the controls, the scorer found no invented value on either test set, without loss of classification. A LoRA adapter trained for 20 minutes on 2,756 notes, run with candidate constraints instead of the examples, reached 97.8 % (+3.7 points over the prompted set-up, 95 % CI +1.5 to +6.9) with one model call per note and a third of the prompt; its remaining 0.8 % invented values were quotes that were not word for word. With the full controls it reached 97.2 % with none found. Added on top of the same controls, the adapter's own gain was smaller and uncertain (+2.3 points, 95 % CI including zero). Five test labels were corrected after a blind second review of the disputed labels (data set v2.1). Against the hosted reference the trained model was on par on unseen families: +1.2 points (95 % CI −1.6 to +5.1), no difference beyond noise; neither superiority nor equivalence was shown. Even the sign depends on one label ruling: with the 12 purified-water notes that also name a recently replaced sampling valve labelled unclear instead of material issue, the difference is −1.0 (95 % CI −3.5 to +1.3), while the training gain over the prompted set-up holds (+3.1, 95 % CI +1.4 to +5.8). The classifier fell behind on new causes (88.9 %) and, as a pre-registered pre-filter, lowered macro-F1 (−2.9), but as a second opinion it flagged 13 of the model's 20 errors, together with 91 correct answers.

**Conclusion.** Within the limits of this study – synthetic data, one base model, one training run per variant – the results indicate that a small self-hosted open model can perform on par with a hosted reference on a narrow, synthetic GMP task. This took two separate remedies: task-specific training for the class and deterministic quality controls in code for the values; neither replaced the other. Label review by people, real plant notes, repeatability tests and site-specific validation are still pending; the study does not establish GMP compliance.

## 1. Introduction

### 1.1. Use case: deviation triage

A deviation is any departure from an approved instruction, specification or expected result in pharmaceutical manufacturing. It starts as a few lines written by an operator, shift lead or technician – often in a hurry, sometimes in German, sometimes as a handover note or an electronic batch record (eBR) entry, for example: *“High-shear granulator stopped during wet massing of batch B2611-042, impeller drive tripped on overcurrent at 03:15, maintenance called.”* (an illustrative note in the style of the data set). Quality assurance (QA) then has to triage it: is it an **equipment failure**, a **process parameter excursion**, a **documentation error**, a **material issue**, or unclear and in need of **review**? Which equipment, which batch, when, and which words of the note support the decision? This first sorting decides who investigates and how urgently.

The task is therefore a **text classification with structured information extraction**: one of five classes plus three fields copied from the note and a supporting quote. The sorting is routine but must be right, and the record must not contain anything that nobody observed: EU GMP Annex 11 and the data-integrity principles summarised as ALCOA+ (attributable, legible, contemporaneous, original and accurate, plus complete, consistent, enduring and available) require records to reflect what was observed ([European Commission, 2011](#ref-european-commission-2011); [FDA, 2018](#ref-fda-2018); [MHRA, 2018](#ref-mhra-2018)). A draft Annex 22 now addresses artificial intelligence in GMP-relevant applications directly ([European Commission, 2025](#ref-european-commission-2025)). In this study the model only *prepares* the record; a person decides.

**Why a language model for a classification task?** Classic classifiers – a bag-of-words model or a fine-tuned encoder such as BERT ([Devlin et al., 2019](#ref-devlin-2019)) – are efficient and deterministic at inference, but they need many labelled examples per class, and extracting fields or quotes needs separately trained components; our bag-of-words baseline reached 74 % macro-F1 in the pre-study. A generative language model reads messy, bilingual text without feature engineering and returns class, fields and quotes in one answer. It is used here *as* a classifier and extractor: with temperature 0 and the output constrained to a JSON schema, the same note should yield the same record (greedy decoding); batched GPU inference can still change rare answers between runs, and repeatability was not measured in this study. It remains a probabilistic model underneath, however: it can be confidently wrong and it can produce plausible values that are not in the text. Much of this study is about controlling exactly that second risk.

### 1.2. Benefits of small models in pharma

Large hosted language models solve such tasks well with prompting alone. In a pre-study on the same task (experiment 1|26, [Cancemi, 2026](#ref-cancemi-2026)) four large hosted models reached 96.7–99.7 % macro-F1. For a plant, however, a hosted model can bring three drawbacks: the notes leave the site, the provider decides when a model version changes or is retired (some offer pinned versions or private deployments by contract), and training on the plant's own cases depends on what the provider offers. A small open-weight model – a few billion parameters, small enough for one GPU or a workstation – avoids these by construction: it can run on site, its version is frozen with the validated system, and it can be adapted to the plant's own vocabulary and cases. The open question is whether it can be made good enough.

### 1.3. Research questions

This report asks: **how good can one small model on hardware under the plant's control become when the right quality controls are put around it and task knowledge is trained into it, and which lever contributes what?** We separate four research questions:

1. **RQ1** – Which levers improve the *class*, and which prevent *invented values*?
2. **RQ2** – What does task-specific fine-tuning add when the pipeline is already in place, and how much data does it need?
3. **RQ3** – What does each set-up cost per note, and on what hardware could it run?
4. **RQ4** – Does a small self-hosted model reach the performance range of a hosted model on the same notes, so that data and model version can stay in the plant?

The contributions are a reproducible method (generator-assigned labels, star-shaped writing, switchable quality controls, paired and family-clustered statistics), its results for this use case, and a discussion of operation, cost and quantisation.

### 1.4. The virtual plant

The experiment belongs to pharma|40, a non-commercial initiative that runs a living virtual pharmaceutical plant with master data, production, logistics, quality and maintenance (pharma40.de). The plant runs on a rented server (VPS) in Docker containers: a plant API with emulated industrial systems (enterprise resource planning ERP, manufacturing execution MES, laboratory information LIMS, maintenance management CMMS, document management), a machine simulation in Node-RED that publishes its values over MQTT, and PostgreSQL with TimescaleDB as plant database and historian; web apps (Astro, hosted on Vercel) and hosted services such as Supabase for sign-in complete the platform. Not every part has to be equally real: each part sits on one of four layers – **mock-up** (screens with fixed data), **emulation** (simple software that behaves like a large system, with its data, states and interfaces), **simulation** (behaviour over time, generated as a real line would generate it) and **implementation** (code as in a real plant). Deviation triage is a candidate assistant for the plant's quality processes; this experiment tests the model behind it with synthetic notes before it touches plant data.

## 2. Methods

### 2.1. Task and output contract

Input is one free-text note (on average 42–47 words, English or German). Output is one JSON object with six fields: `class` (one of five), `equipment_id`, `batch_id` and `timestamp` (each only if written in the note, otherwise null), `evidence` (word-for-word quotes) and `abstain` (true when the class is *uncertain_review*). Taxonomy, schema and grading rubric are fixed at version 1.0.0. The record prepares a human decision; it never replaces it.

### 2.2. Data

**Labels from code.** A generator chooses for each note the cause family, class, equipment, batch, time, writing style (formal, sloppy, handover, German, eBR entry) and language. Models only write the text from this skeleton; they never set the label. Disagreements can therefore be judged against a fixed reference label instead of one model's opinion against another's. The label is the class the generator intended; a written note can still leave out or blur the decisive fact, which the checks below and the owner rulings catch only in part.

**Cause families.** A cause family is one concrete, recurring cause within a class, known by construction rather than found by a root-cause investigation – for example *main bearing of the tablet press worn: vibration and noise, press stopped* (equipment failure), *end-of-drying loss on drying outside the range, dryer working normally* (parameter excursion) or *second-person verification not signed* (documentation error) – with its decisive fact, a typical confounder (red herring) and the equipment it occurs on. Notes of one family share their cause but differ in writer, style, equipment, batch and wording. The family, not the note, is therefore the real unit of generalisation. 150 families (30 per class) were drafted with a language model and reviewed by the owner. They were split per class 18/3/9 into training, dev and test families *before* any note was written, so test families never appear in training.

**Writers and checks.** Every writer received fresh skeletons from a central hub and returned notes to it; no model edited another model's text (a star, not a chain). Code checks rejected notes in which given strings were missing or repeated, other identifiers or times appeared, the class was named, a quote was not verbatim, or the language or length was wrong (7.5 % of training notes). An independent checker model (DeepSeek-chat) labelled every test note without seeing the reference label.

**Owner rulings and a second review.** The 65 test notes on which the checker disagreed, and one note with a code-check finding, were settled by 66 written owner rulings before any test result was seen. All 66 kept the generator's label, and most were applied by rule rather than note by note: 20 by a family ruling (MI24, purified water: a microbial count above the action limit at a point of use is a material issue), 38 by a class-pair rule (a parameter outside its range with the equipment checked and fine stays a parameter excursion: “a suspicion is not a cause”) and 8 note by note. After version 1.23 a blind second review relabelled the 65 disputed notes and 15 random control notes from the note text and the written rubric alone, without seeing reference or checker labels; it was made by a language model (Claude Fable 5.2), not by a person. It disagreed with the reference on 19 notes and on none of the 15 controls. The author delegated the decision on these labels; it followed one rule: a label changes only where the ruling that set it does not meet its own written condition, or where the note contradicts the label. Five labels changed to *uncertain_review* (data set v2.1, with a changelog in the repository): four unseen excursion notes in which no equipment check is written, so the class-pair rule did not apply, and one seen note that states the value was within specification. The other 14 disagreements fall under rulings written before the results and were kept. Twelve of them are MI24 notes that also name a recently replaced sampling valve, which the second reviewer read as a second open cause; relabelling them after seeing the results would be post hoc, so the family ruling stays and its effect is reported as a sensitivity analysis (§3.4, §4.10). All results in this version are scored on v2.1, from the unchanged model outputs.

**Rule on model outputs.** Outputs of commercial chat models may be scored but not used to train other models. Training and dev text therefore came only from open-weight models over APIs (DeepSeek-chat, GLM-5.3-Flash); test text came from other writers (Claude Fable 5.2 and Opus, ChatGPT and Kimi 3 in subscription chats; Kimi K3 and gpt-oss-120b over the Nebius API). Training and test are thus separated by writer, and the unseen test set also by family, so the tests measure transfer to new writers and, on the unseen set, to new cause families – not matching of the training writers' style. The two test sets also differ from each other in writers and route (chats against API), so the gap between them does not isolate the effect of new causes.

**Table 1.** Data set v2.1 (v2 frozen 23.11.2026; v2.1 of 7.12.2026 differs in five test labels; SHA-256 checksums in `data/v2.1/MANIFEST.json`). Mean note length 42–47 words (range 7–120). For a few chat batches the MANIFEST records the writing model as assumed or not stated.

| Split | Notes | Families | Writers | Purpose |
|---|---|---|---|---|
| train | 2,756 | 90 | DeepSeek-chat, GLM-5.3-Flash | fine-tuning, retrieval pool |
| dev | 270 | 15 | DeepSeek-chat, GLM-5.3-Flash | all tuning decisions |
| test, unseen | 900 | 45 | Fable, Opus, ChatGPT, Kimi (chats) | transfer to new causes |
| test, seen | 360 | 90 | Kimi K3, gpt-oss-120b (API) | day-to-day case |

**Label quality.** The set is a *silver* set: generator-labelled, model-written, model-checked. A targeted owner check of 10 notes (rule-settled and random) found no error. A random sample of 100 test notes was prepared for human review; after the freeze the owner reported spot checks of at least half of it with no label error found. These spot checks are recorded in the experiment log, not in the frozen MANIFEST (which records only the 10-note check). They were not documented note by note, the notes are clustered by family, and the checks were made by the author, who also wrote the rulings; a label-error rate therefore cannot be estimated from them.

### 2.3. Metrics and statistics

**Macro-F1** is the unweighted mean of the F1 scores of the five classes; F1 is the harmonic mean of precision (how many notes given a class really belong to it) and recall (how many notes of a class were found). Macro-averaging weighs a rare class as much as a frequent one (worked example in the box below). **Invented values** is the share of answers containing at least one identifier, timestamp or quote that cannot be found in the note (after normalising case, spacing and date formats). It measures one data-integrity risk – values without support in the note – and is deliberately counted per answer, not per field. It does not show that a supported value is the right one, that a required value is present, or that a quote is relevant; field accuracy covers the first two for equipment, batch and time. For example, if a note names “TP-201” and the answer gives `equipment_id` “TP-202”, or quotes a fact the note does not contain, that answer counts once as an answer with an invented value, even when its class is right. **Field accuracy** counts exact matches of equipment, batch and time, including correct nulls. **Accuracy** is the share of notes with the right class; macro-F1 is not a share of correct notes. **Calls per note** counts model requests per note (extra calls come from S3, S4 and S5); together with input and output **tokens per note** it drives running cost and latency.

Confidence intervals (95 %) come from the bootstrap ([Efron and Tibshirani, 1993](#ref-efron-and-tibshirani-1993)). Because notes of one family are correlated, test-set intervals resample whole families (cluster bootstrap, 2,000 replicates); comparisons are paired – both set-ups always see the same resampled families. Note-level paired bootstrap and the exact McNemar test ([McNemar, 1947](#ref-mcnemar-1947)) on correct classes are reported alongside as sensitivity analyses; they ignore the clustering and are therefore optimistic. A difference is called significant when its 95 % family-level interval excludes zero. Dev intervals are note-level (dev has only 15 families) and therefore optimistic. Many set-ups and contrasts are compared without correction for multiple comparisons; apart from the pre-registered cascade (§2.7), comparisons are exploratory. In plain terms, an interval shows how much a score could move on another sample of notes of the same kind; a narrow interval means a stable result.

> **Box 1. Macro-F1, a worked example** (made-up numbers, three classes instead of five). Ten notes: six of class A, three of B, one of C. A model labels all six A notes correctly, labels one B note as A, and labels the C note as A. Class A: 6 correct, 2 wrongly labelled A, so precision 6/8 = 0.75, recall 6/6 = 1.00, F1 = 0.86. Class B: 2 of 3 found, none wrongly labelled B, so precision 1.00, recall 0.67, F1 = 0.80. Class C: never found, F1 = 0. Accuracy is 8/10 = 80 %, but macro-F1 is (0.86 + 0.80 + 0) / 3 = 55 %. Macro-F1 penalises a model that never finds a rare class; in deviation triage the rare class is often the critical one.

### 2.4. Pre-study and what changed

Experiment 1 compared twelve set-ups on 360 notes from 15 unseen families ([Cancemi, 2026](#ref-cancemi-2026); Table 2, Figure 1). Its set-ups fall into three groups: large hosted models as an upper reference, a small hosted mixture-of-experts model (Qwen3-30B-A3B, about 3 B active parameters) as the cheapest hosted option, and Qwen3-8B on one rented GPU, the model this study sets out to improve. We label the Qwen3-8B set-ups **B1** (task only), **B2** (ten examples + schema) and **D1–D3** (with the LoRA adapter: task only, + schema, + ten examples + schema); the pre-study report calls them arms B, C and D. Schema use among the hosted models was uneven: Claude Haiku answered through Anthropic's structured output, which enforces the schema, while DeepSeek's API offers only a plain JSON mode and MiniMax and Inkling ran in plain JSON mode as well; comparisons between hosted models are therefore indicative. Its lessons shaped this study: (i) the bare 8B model invented values in 30 % of answers; (ii) ten examples in the prompt helped classification far more than the JSON schema; (iii) a LoRA adapter trained on only 400 notes without the later pipeline input more than halved invented values (29.7 → 12.2 %) but lost 10.8 points to the examples on unseen families (D1 against B2). Experiment 2 therefore used 150 instead of 50 families, a seven times larger training set, separate writers for training and test, training in the pipeline input format, and switchable quality controls instead of fixed arms.

The bare Qwen3-8B with only the task description (B1) reached 82.8 % macro-F1 and invented a value in 29.7 % of answers (Table 2). Adding ten examples and the schema together (B2) raised macro-F1 to 95.7 %, but invented values stayed at 18.3 %. The adapter set-ups D1–D3 of the same study separate the two levers: the schema alone added 1.6 points (84.9 → 86.5) and left invented values unchanged (12.2 → 11.9 %); the ten examples on top added 9.1 points (86.5 → 95.6) and *raised* invented values to 16.9 %. Valid JSON was near 100 % even without the schema. With ten examples and the schema in place, the adapter added nothing: 95.6 against 95.7 % macro-F1, and 16.9 against 18.3 % invented values (D3 against B2; Figure 1, bottom, shows both against the bare model). The pre-study therefore did not show that fine-tuning is of no use, but that a small adapter trained on little data in another input format adds nothing to good prompting. The main study tests the opposite conditions (§3.4): there the adapter improved classification on unseen causes by 3.9 points over the prompted base, while deterministic controls in code (D-AiQC), not training, removed the invented values (§4.3).

![Figure 1, top: all set-ups of the pre-study](fig1_arms.png)

![Figure 1, bottom: Qwen3-8B on one GPU, paired differences to C](fig1b_qwen3_8b.png)

**Figure 1.** Pre-study (experiment 1, data set v1, 360 notes from unseen families). Top: a, macro-F1 with 95 % bootstrap CI over notes (not families); b, answers with an invented value (“unsupported claim” in the pre-study’s terms), grouped by where the model runs; within a group from the plain prompt to the most added; the columns show the levers used (examples in the prompt, output constrained to the JSON schema, LoRA adapter). Bottom: Qwen3-8B set-ups on one rented GPU, paired differences to B1, the bare model; right = better for both measures, so the change in invented values is drawn with its sign turned and labelled “more” or “fewer”. Colour uses fixed limits: macro-F1 green ≥ 95 %, amber 85 to < 95 %, red < 85 %; invented values green ≤ 1 %, amber > 1 to 10 %, red > 10 %. Circle = prompting, diamond = post-trained (LoRA adapter); IDs and sizes as in Table 2. Reproduced from [Cancemi (2026)](#ref-cancemi-2026). What the main study changed: §2.4.

**Table 2.** Pre-study, Qwen3-8B and large hosted models (data set v1, 360 notes). Cost from actual API bills. IDs: B1–B2 Qwen3-8B without training, D1–D3 with the pre-study adapter (arms B, C, D of the pre-study report). Sizes: total and active parameters from public model cards; the DeepSeek API answered as model `deepseek-flash`.

| Set-up | Macro-F1 | Invented | $/1k notes |
|---|---|---|---|
| B1 · Qwen3-8B, task only, free JSON | 82.8 | 29.7 % | – |
| B2 · Qwen3-8B, 10 examples + schema | 95.7 | 18.3 % | – |
| D1 · + LoRA v1, task only | 84.9 | 12.2 % | – |
| D2 · + LoRA v1, schema | 86.5 | 11.9 % | – |
| D3 · + LoRA v1, 10 examples + schema | 95.6 | 16.9 % | – |
| Qwen3-30B-A3B (30 B, 3 B active), 10 examples + schema | 94.2 | 21.7 % | – |
| DeepSeek Flash (API alias deepseek-chat; 284 B, 13 B active), 10 examples, JSON mode | 99.2 | 0.3 % | 0.06 |
| Claude Haiku 5.5, 10 examples + schema (structured output) | 98.9 | 1.9 % | 0.10 |
| MiniMax-M3.1-Flash (428 B, 23 B active), 10 examples, JSON mode | 96.7 | 3.1 % | 0.36 |
| Inkling-2-Small, zero-shot | 99.7 | 0.0 % | 0.62 |

### 2.5. AI quality controls (AiQC) and training

The baseline is the strongest plain prompt of the pre-study: Qwen3-8B, task description, ten fixed examples from the training set, output constrained to the JSON schema by guided decoding ([Willard and Louf, 2023](#ref-willard-and-louf-2023)), thinking mode off. Two kinds of lever are added to it. **In-weight**: training changes the model itself (S6, a LoRA adapter). **AI quality controls (AiQC)**: steps outside the weights that shape the model's input or check its output (S1–S5). We sort the controls by how they decide: a **deterministic** control (**D-AiQC**) is code – the same input always gives the same output, and no model judges; a **probabilistic** control (**P-AiQC**) samples the model or calls it again. Some controls combine both: S4 checks and nulls in code but asks the model once for a repair. Each control is a switch in the experiment runner and can be combined freely (Table 3); Figure 2 shows where each acts.

**Table 3.** The switchable quality controls (AiQC) and training. Type: D = deterministic (code), P = probabilistic (samples or calls the model); S6 acts in the weights rather than around the model.

| Control | Type | How it works | Aimed at |
|---|---|---|---|
| **S1** candidates | D | Regular expressions and a master-data lookup extract every equipment ID, batch and full timestamp before the model runs; the schema is built per note, so each field may only take one of these values or null. | invented IDs, batches, times |
| **S2** similar examples | D | The ten training notes most similar to the input (TF-IDF, cosine) replace the fixed examples (cf. [Liu et al., 2022](#ref-liu-2022)). | class, esp. new causes |
| **S3** self-consistency | P | Three answers (temperature 0 and twice 0.7); if the class is not unanimous, the record goes to a person ([Wang et al., 2023](#ref-wang-2023)). | doubtful cases |
| **S4** grounding check | D + P | Code checks every value and quote against the note; on a violation one repair request names it; what still fails is set to null or dropped. | remaining invented values |
| **S5** miss screen | D + P | A Naive Bayes classifier trained on the training set flags possible equipment failures that the model did not call; flagged notes get one focused follow-up question. | missed critical class |
| **S6** LoRA | in-weight | Adapter trained on the training set in the pipeline input format (§2.6). | everything; shorter prompt |

![Figure 2](figure2.svg)

**Figure 2.** Where code, language models and people act. 1: the generator fixes the reference label before any text exists; models only write and pre-check, code checks reject broken notes, and the owner rules only on disagreements. 2: the pipeline for one note; S1, S2 and the schema are code; S4 checks and nulls in code but may ask the model once for a repair; S5 is a small statistical model with fixed output plus one model follow-up; the language model decodes greedily at temperature 0 (repeatability not measured), and only S3 samples at random. 3: every run is scored by code against the generator's reference labels, so no language model grades another; the labels themselves were written and pre-checked with models (§2.2). Each test set-up ran once; the test sets were reused for later, documented arms (§2.7).

### 2.6. Fine-tuning

Adapters use LoRA ([Hu et al., 2022](#ref-hu-2022)): small low-rank matrices are trained next to frozen base weights. The training examples have exactly the input the adapter later sees in the pipeline – system prompt, note and the S1 candidate list – and the generator's label as target; the loss covers only the answer tokens. The prompt is rendered as vLLM renders it at inference with thinking off, so training and use see identical tokens. No examples are in the prompt: the adapter is meant to replace them. Three variants test data amount and capacity (Table 4); the 1,009-note subset takes the same share of notes from each of the 90 training families.

**Table 4.** Training set-up (identical for all variants unless stated). Loss = cross-entropy on answer tokens.

|   |   |
|---|---|
| Base model | Qwen/Qwen3-8B ([Qwen Team, 2025](#ref-qwen-team-2025)), BF16, Hugging Face snapshot `b968826d` |
| LoRA | rank 16 (variant: 8), α = rank, dropout 0, on q, k, v, o, gate, up, down projections; 43.6 M trainable parameters at rank 16 (0.53 %) |
| Optimiser | AdamW, learning rate 1·10⁻⁴, linear decay, no warm-up, weight decay 0, gradient clipping 1.0 |
| Batch | effective 8 notes (micro-batch 4 × 2 accumulation), gradient checkpointing, no packing, max. length 8,192 |
| Epochs, seed | 2 epochs; seed 42; dev loss every 50 steps |
| Software | transformers 5.22.2, PEFT 0.22.0 ([Mangrulkar et al., 2022](#ref-mangrulkar-2022)), PyTorch 2.14.0 (CUDA 13.0), inside the vLLM 0.34.0 container |

| Variant | Notes | Rank | Steps | Train loss | Dev loss | Minutes |
|---|---|---|---|---|---|---|
| full-r16 | 2,756 | 16 | 690 | 0.056 | 0.061 | 20.0 |
| full-r8 | 2,756 | 8 | 690 | 0.062 | 0.063 | 18.1 |
| 1k-r16 | 1,009 | 16 | 254 | 0.070 | 0.069 | 7.6 |

### 2.7. Procedure and hardware

**Development.** The controls were built and debugged on dev with a hosted stand-in, Qwen3-30B-A3B-Instruct-2507 (mixture of experts: 30 B parameters in total, about 3 B active per token) on Nebius Token Factory, because Qwen3-8B is not offered per token there (12 runs, 16.7 M input tokens).

**GPU session.** Training and all main Qwen3-8B runs took place in one session on a rented virtual machine (Nebius AI Cloud, preemptible): 1 × NVIDIA H200 SXM (141 GB, driver 580.196.07, CUDA 13.0), 16 vCPU Intel Xeon Platinum 8468, 196 GiB RAM, 1.3 TB network SSD, Ubuntu 24.04, Docker 29.10.0. vLLM 0.34.0 ([Kwon et al., 2023](#ref-kwon-2023); image `sha256:0372147e…`) served the base model with 45 % of GPU memory while the adapters trained next to it; each finished adapter was loaded into the running server. The runner on a workstation reached the server through an SSH tunnel, 24 requests in parallel. The session lasted about 1.5 hours; the VM was deleted afterwards.

**Order of work.** All choices – switch combination, adapter variant – were made on dev. The two test sets were then run **once**, with four set-ups fixed before the test run: base (M4), base + S1+S2+S4+S5 (M5), adapter as trained, S1 only (T1), adapter + S1+S2+S4+S5 (T2). The added set-ups are M1–M3 (task only, schema only, examples only), the hosted reference R and the classifier Z; the IDs are the same in Tables 7 and 8 and Figures 3–5. A hosted reference that wrote and checked no data, Inkling-2-Small (zero-shot, schema on, low reasoning effort), ran on the same test notes. **Added baselines.** After the main run, three pure baselines of the base model were fixed and run once on both test sets to measure the levers of the pre-study directly: task text only with free JSON (bare), schema without examples, and ten examples with free JSON. Nothing was tuned on them and no earlier choice changed. They ran on a second rented VM with the same model snapshot, the same vLLM version and temperature 0: 1 × NVIDIA L40S (48 GB), 16 vCPU AMD EPYC Genoa, 94 GiB RAM.

**Classifier arm.** After the main and the added runs, a conventional encoder classifier was trained for the class only: DeBERTa-v3-base ([He et al., 2023](#ref-he-2023); 184 M parameters) with a five-class head, on the same 2,756 training notes (3 epochs, learning rate 2·10⁻⁵, batch 16, at most 256 tokens, seed 42; no selection on dev), in 37 minutes on the CPU of a laptop (Intel Core Ultra 7 258V, 32 GB). On dev a confidence threshold of 0.99 was read off and, with the two combinations below, written into an analysis plan with a checksum (a pre-registration kept in the project repository, not in a public registry) before the classifier predicted either test set once. Combinations: *cascade* – the classifier answers when its top probability is ≥ 0.99, otherwise the language model; *agreement* – the class is accepted when classifier and language model agree, otherwise it goes to a person. The language-model answers are the existing test runs of Table 7; no model was called again. The pre-registered primary partner is the adapter with S1+S2+S4+S5; the adapter as trained (S1) and the base model are secondary. The pre-registration specified a note-level bootstrap; the family-level intervals reported here, as everywhere in this report, are wider. Fields stay with the language model and S1; only the class is scored, so any call saving of the cascade applies to the class only.

## 3. Results

### 3.1. Examples, schema and the bare model

The added baselines measure the pre-study's split between examples and schema (§2.4) directly on the test notes (full results in §3.4). The bare model reached 86.7 % macro-F1 on unseen and 89.2 % on seen families, with an invented value in 36.2 % and 35.3 % of answers. **The schema alone changed nothing** (86.8 %, +0.1 points before rounding; invented values 36.4 %): all 1,260 bare answers were already valid JSON. **Ten examples alone accounted for the whole gain**: 94.1 % macro-F1 (+7.4 points, family CI +3.1 to +12.5; McNemar p < 10⁻¹³) and invented values down from 36.2 % to 21.1 % – essentially the same as examples and schema together (21.0 %). Unlike the pre-study adapter, the bare model profits from examples on both axes: without them it often guesses equipment IDs (equipment accuracy 75 % vs 94 %), and examples show which values belong in which field. What remains after the examples are mostly timestamps completed from partial dates.

### 3.2. Quality controls on dev

Table 5 shows the controls on the stand-in model and on Qwen3-8B; P denotes the combination S1+S2+S4+S5. On both, **invented values were almost all timestamps**: the model assembled a full time from a partial date. On the stand-in, S1 alone cut them from 21.1 % to 1.5 % at no extra call; S4 alone reached 0.0 % with a repair call for about a quarter of the notes; timestamp accuracy rose from 80–81 % to 100 %. **No single control changed classification significantly** on the stand-in. On Qwen3-8B, the combination S1+S2+S4+S5 reached 97.0 % (+2.4, CI −0.4 to +5.3); removing S2 from it cost 5.2 points (91.8 %) – the only control whose removal hurt clearly. S3 tripled calls and tokens and lowered macro-F1 (95.4 %) because split votes routed six records to a person, which this report scores as *uncertain_review* (a routing convention, not a statement about the note). S5 changed nothing: recall of equipment failure was already 100 %. Controls overlap: S1 and S4 both remove invented values, so either alone achieves most of the effect and the pair adds safety rather than accuracy.

**Table 5.** Quality controls on dev (270 notes). Left: hosted stand-in Qwen3-30B-A3B; right: Qwen3-8B on a rented GPU. P = S1+S2+S4+S5. Cost index = tokens per note relative to the base.

| Set-up | 30B F1 | 30B inv. | 8B F1 | 8B inv. | 8B calls | 8B cost |
|---|---|---|---|---|---|---|
| Base | 92.8 | 21.1 % | 94.6 | 20.7 % | 1.00 | 1.00 |
| S1 alone | 91.8 | 1.5 % | – | – | (1.00) | – |
| S2 alone | 94.0 | 22.6 % | – | – | (1.00) | – |
| S3 alone | 92.7 | 20.4 % | – | – | (3.00) | – |
| S4 alone | 92.4 | 0.0 % | – | – | (1.25) | – |
| S5 alone | 92.4 | 20.0 % | – | – | (1.03) | – |
| All (S1–S5) | 93.7 | 0.0 % | 95.4 | 0.0 % | 3.12 | 3.25 |
| P = all − S3 | 94.1 | 0.0 % | 97.0 | 0.0 % | 1.13 | 1.18 |
| P − S1 | 94.0 | 0.0 % | 96.3 | 0.0 % | 1.32 | 1.37 |
| P − S2 | 92.1 | 0.0 % | 91.8 | 0.0 % | 1.08 | 1.10 |
| P − S4 | 93.7 | 3.0 % | 97.0 | 0.7 % | 1.03 | 1.07 |
| P − S5 | 93.3 | 0.0 % | 97.0 | 0.0 % | 1.10 | 1.15 |

For the stand-in, the rows P − X were run as “all − X”, i.e. with S3 on (about three calls per note). Single controls were run on the stand-in only; their calls are shown in brackets. Calls and cost otherwise refer to Qwen3-8B.

### 3.3. Fine-tuning variants on dev

The adapter trained on all 2,756 notes at rank 16 reached 97.8 % as trained (S1, no examples, one call) and 98.4 % with S1+S2+S4+S5 – the only set-ups significantly above the base on dev (+3.2 and +3.8 points). Rank 8 on the same data reached 97.0 / 96.5 %; 1,000 notes at rank 16 only 95.3 / 96.5 %, barely above the base with examples (Table 6). **On dev, with one seed per variant, data amount seemed to matter more than capacity** – a pattern, not a proven effect: the intervals overlap. All adapters kept invented values at 0–0.4 % with S1.

**Table 6.** Adapter variants on dev (270 notes), with base and P for comparison. Δ = paired difference to base, 95 % CI (notes), computed before rounding.

| Set-up | Macro-F1 | Δ (95 % CI) | Inv. | Cost |
|---|---|---|---|---|
| Base (10 examples + schema) | 94.6 | – | 20.7 % | 1.00 |
| Base + P | 97.0 | +2.4 (−0.4…+5.3) | 0.0 % | 1.18 |
| 1k-r16 · S1 | 95.3 | +0.8 (−2.5…+4.0) | 0.0 % | 0.35 |
| 1k-r16 · P | 96.5 | +1.9 (−1.0…+5.0) | 0.0 % | 1.12 |
| full-r8 · S1 | 97.0 | +2.4 (−0.7…+5.6) | 0.4 % | 0.35 |
| full-r8 · P | 96.5 | +1.9 (−1.4…+5.4) | 0.0 % | 1.09 |
| full-r16 · S1 | 97.8 | +3.2 (+0.3…+6.2) | 0.4 % | 0.35 |
| full-r16 · P | 98.4 | +3.8 (+1.1…+7.0) | 0.0 % | 1.08 |

### 3.4. Test sets

On the 900 notes from unseen families (Table 7, Figure 3), the adapter as trained reached **97.8 %** macro-F1 (+3.7 points over the base M4, which differs in three ways – adapter, no examples, S1 candidates; family CI +1.5 to +6.9; McNemar p < 10⁻⁷, 38 notes corrected, 4 broken) with 0.8 % invented values; against the bare model the gain is 11.1 points (CI +6.0 to +18.3) and invented values fall from 36.2 % to 0.8 %. With S1+S2+S4+S5 it reached 97.2 % and 0.0 % invented values; the 0.6-point difference to the adapter alone (0.55 before rounding) is not significant. The base model with the same controls reached 94.9 % (+0.8, CI −1.1 to +2.9, not significant), but 0.0 % invented values. The adapter beat the pipeline without adapter by 2.9 points (CI +0.9 to +6.2). On the 360 notes from seen families, the pipeline with retrieval (S1+S2+S4+S5) reached 100.0 % with and without the adapter (+4.2 over the base, CI +1.7 to +7.5) and the adapter as trained 99.4 % (+3.6, CI +1.2 to +6.7) – here the pipeline with retrieval was as good as the adapter. Per-class F1 of the adapter ranged from 96.1 % (uncertain_review) to 98.9 % on unseen families; the largest gain was in process parameter excursions (89.3 → 96.4 %). The hosted reference Inkling-2-Small, which wrote no data, reached 96.6 % (unseen) and 96.1 % (seen) with 0.0 % / 1.1 % invented values and used 426 output tokens per note (reasoning and answer). On unseen families the trained 8B model was on par with it: the difference was +1.2 points (family CI −1.6 to +5.1; the note-level CI −0.1 to +2.6 ignores the clustering), no difference beyond noise. This shows neither superiority nor equivalence; an equivalence claim would have needed a margin fixed in advance. Even the sign of the difference depends on one label ruling: 14 of R's 31 wrong classes fell in MI24 (purified water above the microbial action limit), whose 20 reference labels the independent checker had all disputed and a family ruling had kept as material issues (§2.2). Twelve of these notes also name a recently replaced sampling valve, which R and the blind second reviewer read as a second open cause. With these 12 notes labelled *uncertain_review* (a sensitivity analysis on top of v2.1, not a data version; last row of Table 7), T1 − R is −1.0 (CI −3.5 to +1.3), again no difference beyond noise, while the training gain holds: T1 − M4 +3.1 (CI +1.4 to +5.8), T1 − M1 +9.9 (CI +5.4 to +16.0). On seen families T1 was 3.4 points above R (CI +1.0 to +6.6, McNemar p = 0.002, 13 notes corrected, 1 broken).

**Accuracy and error types.** The share of notes with the right class on unseen families was 97.8 % for T1 (880 of 900), 97.2 % for T2, 96.6 % for R, 94.9 % for M5 and 94.0 % for M4. One of T1's 20 wrong classes was an equipment failure labelled a documentation error; the others were mostly material issues and unclear notes confused with neighbouring classes – eight unclear notes were answered as parameter excursions, four of them notes whose label v2.1 corrected. T1's 0.8 % invented values were seven quotes that were not word for word in the note; no identifier or time was invented, and all equipment, batch and time fields matched the reference exactly (900 of 900). **No invented value does not mean a complete or correct record**: T2 left the batch field empty in 15 material-issue notes that named the material lot (T1 filled all 15 correctly), and the untrained pipeline M5 chose a wrong batch value that does appear in the note in 7 notes and left it empty in one. Such values pass the invented-value check; only field accuracy shows them.

**Table 7.** Test sets, run once. Macro-F1 on the unseen set with 95 % CI from a family-level bootstrap; invented values as point estimates (their CIs are in the run reports). Δ = paired difference to the base set-up M4 (family CI), computed before rounding. IDs: M1–M5 Qwen3-8B without training, T1–T2 post-trained, R hosted reference. Tokens per note summed over all calls. Field accuracy = equipment / batch / time. The first three rows were added after the main run (on an L40S, §2.7). Scored on data set v2.1. The last row is a sensitivity analysis on the unseen set: the 12 notes of family MI24 that name a recently replaced sampling valve labelled *uncertain_review* instead of *material_issue* (§2.2); Macro-F1 = T1 / R, Δ = T1 − R with family CI. (Version 1.24 showed T1 against R without family MI24 on data set v2.)

| Set-up | Unseen families (900 notes, 45 families) – Macro-F1 | Unseen families (900 notes, 45 families) – Δ F1 (95 % CI) | Unseen families (900 notes, 45 families) – Invented | Unseen families (900 notes, 45 families) – Fields % | Unseen families (900 notes, 45 families) – Tokens in / out | Unseen families (900 notes, 45 families) – Calls | Seen families (360 notes) – Macro-F1 | Seen families (360 notes) – Δ F1 (95 % CI) | Seen families (360 notes) – Invented |
|---|---|---|---|---|---|---|---|---|---|
| M1 · Qwen3-8B · task only, free JSON (bare) | 86.7 (78.8–92.4) | −7.4 (−12.5…−3.1) | 36.2 % | 75/95/77 | 752 / 117 | 1.00 | 89.2 | −6.7 (−11.1…−2.8) | 35.3 % |
| M2 · Qwen3-8B · schema, no examples | 86.8 (78.9–92.5) | −7.2 (−12.3…−3.0) | 36.4 % | 75/95/77 | 752 / 117 | 1.00 | 89.5 | −6.4 (−10.8…−2.6) | 35.3 % |
| M3 · Qwen3-8B · 10 examples, free JSON | 94.1 (90.0–96.7) | +0.0 (+0.0…+0.0) | 21.1 % | 94/98/81 | 2,394 / 84 | 1.00 | 95.8 | −0.0 (−0.9…+0.7) | 21.1 % |
| M4 · Qwen3-8B · 10 examples + schema (base) | 94.1 (90.0–96.7) | – | 21.0 % | 94/98/81 | 2,394 / 84 | 1.00 | 95.8 | – | 21.9 % |
| M5 · Qwen3-8B · S1+S2+S4+S5 | 94.9 (90.9–97.2) | +0.8 (−1.1…+2.9) | 0.0 % | 100/99/100 | 2,770 / 95 | 1.11 | 100.0 | +4.2 (+1.7…+7.5) | 0.0 % |
| T1 · Qwen3-8B post-trained · S1 (as trained) | 97.8 (96.4–98.7) | +3.7 (+1.5…+6.9) | 0.8 % | 100/100/100 | 804 / 80 | 1.00 | 99.4 | +3.6 (+1.2…+6.7) | 0.6 % |
| T2 · Qwen3-8B post-trained · S1+S2+S4+S5 | 97.2 (95.3–98.4) | +3.1 (+0.4…+6.6) | 0.0 % | 100/98/100 | 2,595 / 84 | 1.05 | 100.0 | +4.2 (+1.7…+7.5) | 0.0 % |
| R · Inkling-2-Small · zero-shot (hosted reference) | 96.6 (92.3–99.1) | +2.5 (−0.7…+6.2) | 0.0 % | 99/100/96 | 813 / 426 | 1.00 | 96.1 | +0.2 (−2.4…+2.9) | 1.1 % |
| T1 vs R, MI24 sampling-valve notes as uncertain_review | 96.5 / 97.5 | −1.0 (−3.5…+1.3) | – | – | – | – | – | – | – |

![Figure 3](fig2_pipeline.png)

**Figure 3.** Main study: test sets of experiment 2 (IDs as in Table 7). a: macro-F1 with 95 % CI over families (each row has two marks, labelled at the left: circle = unseen families, square = seen families); b: answers with an invented value; c: input tokens per note (grey, thousands) and model calls per note (dark) on the unseen set. The columns show the levers used: examples, schema, LoRA and the quality controls (column Steps: S1 and S2 are code, S4 and S5 code with a possible model call, §2.5; with S1 the schema is built per note, with S2 the examples are the ten most similar training notes). “Post-trained” = with the task adapter (LoRA). Colour uses the fixed limits of Figure 1. The rule separates the hosted reference model from the Qwen3-8B set-ups; the first three rows were added later on an L40S.

### 3.5. Cost per note

Running cost follows tokens and calls. Without examples in the prompt the adapter needs 804 instead of 2,394 input tokens per note (Table 7). Priced at public per-token rates for Qwen3-8B – from $0.06 per million tokens (SiliconFlow, as listed by [TypingMind, 2026](#ref-typingmind-2026)) to $0.117 input / $0.455 output ([OpenRouter, 2026](#ref-openrouter-2026)) – 1,000 notes cost $0.15–0.32 with the base set-up, $0.17–0.37 with the controls, **$0.05–0.13 with the adapter** and $0.16–0.34 with adapter and controls. Measured on the H200 (24 parallel requests, GPU not saturated), throughput was 112,000 notes per hour for the base, 98,000 for the adapter and 40,000–47,000 with the controls, whose retrieval ran on the workstation. Training the chosen adapter took 20 GPU-minutes ($1.83 at the H200 list price of $5.50 per hour; all three variants $4.20) – GPU time only; the whole 1.5-hour session would be $8.25 at list price, before data generation, review and engineering.

### 3.6. Side study: a conventional classifier alone and as a partner

On dev the classifier looked strong: 95.7 % macro-F1, above the base model (94.6 %) and close to the adapter (97.8 %), and the cascade with the base model reached 98.0 %. On the test sets it did not hold (Table 8, Figure 4). On unseen families the classifier alone reached **88.9 %**, 8.9 points below the trained 8B model (family CI −13.7 to −5.5), and 5.6 % of its answers with a score ≥ 0.99 (a model score, not a calibrated probability) were wrong. The pre-registered cascade therefore lowered macro-F1 against the language model alone: −2.9 with the primary partner, the adapter with S1+S2+S4+S5 (family CI −5.6 to −0.6; note-level CI as pre-registered −4.5 to −1.3), and −3.3 with the adapter as trained (CI −5.9 to −1.4); with the base model the loss (−1.5) was not significant. It saved 88 % of the model calls for the class; the fields still need the language model and S1, so in a full workflow the saving would be far smaller. On seen families the classifier reached 99.2 %; there the cascades stayed within 0.6 points of the trained model (99.2–99.4 % against 99.4–100 %, CIs including zero) with 2 % of the calls and lifted the base model by 3.3 points (CI +0.8 to +6.3). **Agreement** worked on both test sets: with the adapter the two models agreed on 88 % of the unseen notes, which were 99.1 % correct; the 104 disagreements contained 13 of the adapter's 20 errors and 91 notes the adapter had right (with the adapter and S1+S2+S4+S5: 88 % agree, 98.9 % correct, 16 of 25 errors among the disagreements). Read the other way round (exploratory, after the pre-registered run): with the language model first and the classifier as a checker, a person would look first at 12 % of the notes, and seven errors in 900 would not be flagged – a way to prioritise review, not to skip it (§4.8).

**Table 8.** Classifier arm on the test sets (class only). Macro-F1; Δ = paired difference to the language model alone (for Z alone: to T1), 95 % CI from a family-level bootstrap. Z = the trained classifier; T1, T2, M4 as in Table 7; the cascade Z → T2 is the pre-registered primary comparison. Calls = share of notes that still need the language model for the class (the fields always do). Agreement = share of notes where classifier and model agree, and accuracy on them; errors caught = model errors among the disagreements.

| Set-up | Unseen F1 | Δ (95 % CI) | Calls | Seen F1 | Δ (95 % CI) |
|---|---|---|---|---|---|
| Z · DeBERTa-v3-base (trained) alone | 88.9 | −8.9 (−13.7…−5.5) | 0 % | 99.2 | −0.3 (−1.3…+0.7) |
| Cascade Z → T2, post-trained + S1+S2+S4+S5 (primary) | 94.4 | −2.9 (−5.6…−0.6) | 12 % | 99.4 | −0.6 (−1.5…+0.0) |
| Cascade Z → T1, post-trained + S1 | 94.5 | −3.3 (−5.9…−1.4) | 12 % | 99.2 | −0.3 (−1.0…+0.0) |
| Cascade Z → M4, untrained, 10 examples + schema | 92.6 | −1.5 (−3.7…+0.5) | 12 % | 99.2 | +3.3 (+0.8…+6.3) |
| Agreement Z + T1 | 88 % agree, 99.1 % correct; 13 of 20 model errors caught; 91 correct answers sent to a person |  |  | 99 % agree, 99.7 % correct; 1 of 2 caught |  |

![Figure 4](fig4_classifier.png)

**Figure 4.** Side study: a conventional classifier, Z = DeBERTa-v3-base (“base” is the model size; trained on the same 2,756 notes), on the 900 notes from unseen families. a: does Z improve the best set-up without it? Paired differences in macro-F1 to T1 with 95 % CI over families, for Z alone, the cascade Z → T1 and the pre-registered cascade Z → T2 (Z answers at confidence ≥ 0.99, otherwise the language model; here against T1, in Table 8 against T2). All three are clearly worse. b: where Z helps – as a check on T1: answers are accepted where both agree and otherwise sent to a person; without the check 20 wrong answers pass, with it 7, while a person sees 104 notes (12 %). Seen families: Table 8.

## 4. Discussion

### 4.1. Classification and grounding are separate problems

The clearest result is a division of labour (RQ1). **Which class** is decided by what the model has seen: examples in the prompt (+7.4 points on the unseen test notes), similar examples where similar cases exist (S2: −5.2 points on dev when removed; the whole pipeline with S2, not S2 alone, +4.2 on seen test families), or training (the adapter set-up T1, +3.7 on unseen families against the prompted base; on top of the same controls +2.3, uncertain). **Whether the values are true** is decided by code: candidates from the note plus a per-note schema (S1) and a check with repair (S4) brought invented values from 21 % to 0 % on every model tested, as found by the scorer. A general JSON schema did neither – measured on the test notes it changed macro-F1 by 0.1 points and invented values not at all; it constrains the form, but the bare model already produced valid JSON in all 1,260 answers. Examples lowered invented values (36 → 21 %) because they show which values belong in which field, but they could not remove them: the remaining errors are mostly timestamps completed from partial dates, a habit that only code stops. For GMP use this suggests a design rule: never rely on the model for data integrity; let code decide which values may appear, and let the model choose among them. Code can only ensure that a value appears in the note; whether it is the right value, and whether a required value is missing, needs field checks and human review (§3.4).

### 4.2. Understanding the impact of the quality controls

Table 9 summarises what each measure did, on which axis, and whether it acts through deterministic code or through a model (Figure 2 shows where each sits in the flow). Two patterns stand out. First, every measure that stopped invented values rests on **deterministic code** (D-AiQC) – S1 entirely, S4 through its check and nulling (its repair request is a model call, but what still fails is nulled by code); they work by construction and in the same way on every model, which also answers the concern of letting AI check AI: no language model decides whether a value is grounded, and no language model grades the results. The measures that raised macro-F1 are those that change what the model *knows*: examples, retrieval and training. Second, the only purely probabilistic control (S3, P-AiQC, built on **random sampling**) gave no benefit. Controls also overlap: S1 and S4 remove the same timestamps, and S2 and the adapter supply the same knowledge, so their effects do not add up.

**Table 9.** What each measure did. ▲ improves, ▲▲ strongly, ▼ worsens, ○ no clear effect; cost = tokens and calls per note. Deterministic: the same input always gives the same output. The encoder row was measured after the main run (§3.6); the last row is reserved for the next phase (expected effect, not measured).

| Measure | How it acts | Macro-F1 | Invented values | Cost per note | Evidence |
|---|---|---|---|---|---|
| Ten fixed examples in the prompt | model input (text) | ▲▲ +7.4 (bare → examples) | ▲ 36.2 → 21.1 %; with the v1 adapter ▼ | ▼ prompt ×3 | test, pre-study |
| General JSON schema | code: constrained decoding | ○ +0.1 | ○ | ○ | test, pre-study |
| Candidates + per-note schema (S1) | code: regex, master data, schema | ○ | ▲▲ 21 → 1.5 % | ○ no extra call | dev, stand-in model |
| Similar examples (S2) | code: TF-IDF retrieval | ▲▲ dev: −5.2 without S2 · test (pipeline): seen +4.2, unseen +0.8 | ○ | ○ | dev ablation; test pipeline |
| Self-consistency (S3) | model, random sampling | ○ / ▼ (95.4 vs 97.0) | ○ | ▼▼ calls ×3 | dev |
| Grounding check + repair (S4) | code check; model repair; code nulling | ○ | ▲▲ → 0.0 % | ▼ repair call for about 10–25 % of notes; 1 % with the adapter | dev, test |
| Miss screen (S5) | statistical model (deterministic) + model follow-up | ○ nothing to catch | ○ | ▼ extra call for 3–10 % | dev |
| LoRA adapter, 2,756 notes (S6) | model weights | ▲▲ instead of examples, with S1: unseen +3.7 · seen +3.6; on top of the controls +2.3 (uncertain) | ▲ 0.6–0.8 % with S1 (quotes only) | ▲▲ −66 % input tokens, 1 call | test |
| Fine-tuned encoder (DeBERTa-v3-base) | model, deterministic output | ▼ alone: unseen −8.9 · seen −0.3; as second opinion 13 of 20 errors caught | – copies nothing; fields via S1 | ▲ runs on a CPU (not timed); cascade saves 88 % of class calls | test, pre-registered |
| Closed loop of QA corrections | human review + re-training | ▲ expected over time | ▲ expected | one-off re-training | next phase |

### 4.3. What training changes, and what it does not

Experiment 1 concluded that fine-tuning lost to examples on unseen causes; experiment 2 reverses this (RQ2). To see why, Figure 5 compares every adapter of both studies with the same Qwen3-8B without the adapter, on the same notes, in two ways: *instead of* the ten examples (adapter without examples against ten fixed examples), and *on top of* the same set-up (same prompt and controls, with and without adapter). Three lessons follow; the first two concern the class, the third the values.

**First, the recipe decides whether training can replace examples.** The pre-study adapter – 400 notes from 50 families, trained without the later pipeline input, rank 8 – lost 9.2 points to the ten examples (D2 against B2, both with the schema; CI −12.3 to −5.8). Trained on the pipeline input, the main-study adapters moved in the opposite direction, ordered by data and capacity: 1,009 notes at rank 16 +0.8 points on dev, 2,756 notes at rank 8 +2.4, at rank 16 +3.2 (CI +0.3 to +6.2) – and on the test sets +3.7 on unseen and +3.6 on seen families, both clear (T1 against M4: the adapter replaces the examples and runs with S1, so this compares set-ups, not the adapter alone). The adapter then needs no examples, so the prompt shrinks to a third (§3.5). With one training run per variant, the order of the dev rows is a pattern rather than a proven ranking, but its direction is consistent: enough data from enough families, in the format used in operation.

**Second, on top of good controls, training gives an indication, not yet proof.** Against the untrained pipeline with retrieval of similar examples (S2), the adapters of 1,009 notes and of rank 8 changed nothing on dev (−0.5 points each). The adapter of rank 16 on all notes was ahead on dev (+1.4, CI −0.8 to +3.7) and further ahead on the 900 unseen test notes (+2.3, 95 % CI −0.0 to +5.7, which includes zero); on seen families both reached the ceiling of 100 %. Two sets pointing the same way suggest a modest effect, but neither interval excludes zero: a hypothesis for a follow-up, not a finding. (The adapter with S1 alone, without retrieval, was 2.9 points ahead of the untrained pipeline, CI +0.9 to +6.2, §3.4; adding retrieval to the adapter did not add to that.) A plausible mechanism: retrieval can only supply cases similar to the note, the adapter generalises to causes it has not seen. Whether the effect holds should be tested in a follow-up study with several training runs per variant and a larger set of unseen families.

**Third, training does not take care of the values.** In the pre-study the adapter lowered invented values (6.4 points fewer than the examples) but left 12–17 % of answers with an invented value; in the main study, wherever adapter and comparison used the same controls, training changed invented values by 0.0 points – the controls had already removed them. The controls S1+S4+S5 alone (code checks, S4 and S5 with possible model calls; with the ten fixed examples) lowered invented values by 20.7 points on dev, to 0.0 %, at a cost of 2.8 points of macro-F1 that retrieval (S2) or the adapter recovered. This is the division of labour of §4.1 seen from the training side: **in-weight** knowledge for the class, **D-AiQC** for the values; neither replaces the other.

**How to train for such a task** – practical rules from both studies, within their limits (one base model, synthetic data, one run per variant):

- Train on exactly the input used in operation: the same system prompt, the same candidate list, the same chat template, thinking off. An adapter trained in another format lost to examples.
- Use enough data from enough cause families: about 2,800 notes from 90 families gave a clear gain; about 1,000 from the same families did not clearly (one training run each).
- Rank 16 was ahead of rank 8 on dev (within noise); 2 epochs at a learning rate of 1·10⁻⁴ sufficed (Table 4). The GPU time for training cost under two dollars.
- Drop the examples after training; the adapter replaces them and the prompt shrinks to a third.
- Keep the deterministic controls around the trained model; training does not remove invented values.
- Judge an adapter paired against the same set-up without it, with intervals over cause families, and on both measures.

A practical candidate is therefore adapter + S1 + S4 – the shortest prompt, one call per note plus a repair call where S4 finds a violation. This combination was not run on the test sets. There, the adapter with S1 (T1) reached 97.8 / 99.4 % with 0.8 / 0.6 % invented values (all non-verbatim quotes), and the adapter with S1+S2+S4+S5 (T2) 97.2 / 100 % with none found; on dev, adapter + S1 + S4 reached 97.8 % with none. Its joint performance should be confirmed on fresh test data. S2 is best reserved for set-ups without an adapter.

![Figure 5](fig5_training.png)

**Figure 5.** What training changes. Qwen3-8B with a LoRA adapter against the same model without it, paired; right = better for both measures. Top: the adapter instead of ten fixed examples (in the main study the adapter runs with S1, so invented values are not compared there). Middle: the adapter on top of the same prompt and controls (pre-study B2; main study M5, the untrained pipeline S1+S2+S4+S5). Bottom: the deterministic controls S1+S4+S5 without training, on dev. Green or red: the 95 % CI excludes 0; blue: only the 90 % CI excludes 0 (an indication; exploratory category, chosen after the results); grey: neither. CIs over notes (pre-study, dev) or over cause families (test sets).

### 4.4. Why a small model for a specialised task

The large hosted models of the pre-study were very good without any training (DeepSeek Flash 99.2 %, Inkling-2-Small 99.7 %, Table 2), and they invented few values. A small model needed the controls and an adapter to reach that range – and then performed on par with the hosted reference on the same test notes (unseen families: +1.2 points, not significant, and −1.0 with the sampling-valve notes of family MI24 labelled unclear, §3.4; seen families: +3.4 points). It is still the better fit for a plant for four reasons: (i) **data stays on site** – deviation notes name products, batches and people; (ii) **the version is fixed** – a validated model does not change because a provider updates it, which matters under Annex 11 and the draft Annex 22; (iii) **it can be trained on the plant's own cases** and their QA corrections, in a loop the plant controls itself (some hosted providers offer fine-tuning, but on their terms and infrastructure); (iv) **it is cheap and light** – 16 GB of weights, a 175 MB adapter per task. The task is narrow (five classes, three fields, one quote), which is where a small specialised model can be expected to close the gap to general large models – as it did here against the one hosted reference tested, in one prompt configuration. This agrees with independent benchmarks in which fine-tuned smaller models outperformed much larger zero-shot models in text classification, most clearly on specialised tasks ([Bucher and Martini, 2024](#ref-bucher-and-martini-2024)); this study adds the GMP setting and the second error type, invented values.

### 4.5. Cost

Per note (RQ3), all options cost fractions of a cent (§3.5). The adapter has the lowest running cost of all Qwen3-8B set-ups because it needs no examples. At per-token prices – which assume a provider that keeps its GPUs busy (see the caveats below) – it is in the range of the cheapest large APIs of the pre-study (DeepSeek Flash $0.06, Claude Haiku $0.10 per 1,000 notes, which benefit from prompt caching) and well below Inkling-2-Small ($0.62). Calls per note multiply cost and latency: S3 tripled both for no gain, while S4 added a repair call for about 10–25 % of the notes without an adapter and 1 % with it. Two caveats apply. Not every API provider serves a custom LoRA adapter; where none does, the route is self-hosting. And self-hosted cost is a matter of utilisation, not notes: a GPU costs per hour whether busy or idle. If a plant writes, for example, a few hundred notes a day, no GPU server is kept busy – the argument for the small model there is control, not price.

### 4.6. Operation and infrastructure

For operation (RQ3) the limiting resource differs from training. For one request at a time, generation speed is mostly limited by memory bandwidth: every generated token reads all weights once, so an idealised estimate is tokens per second ≈ bandwidth ÷ model size; prompt processing, kernels and batching also matter. Qwen3-8B needs about 16 GB in 16-bit precision (BF16; 9 GB at 8 bit, 5 GB at 4 bit); with the adapter, an 8,192-token context and a few parallel requests about 30 GB in total – 48–64 GB is comfortable, and more memory does not make it faster. Table 10 places hardware in three tiers. Only the H200 row is measured in this study; other speeds are published community measurements of Qwen3-8B at 4 bit or our estimates.

**Table 10.** Hardware tiers for Qwen3-8B with one adapter (throughput and prices are approximate). Decode speed for one stream at 4 bit unless stated. Notes per hour: rough estimates for one stream with ~800 input and ~80 output tokens per note, including prompt processing and overhead; batching multiplies throughput on GPUs. Only the H200 row is measured in this study; all other rows are published community measurements or estimates. Prices: list prices in US dollars, November 2026.

| System | Memory · bandwidth | Tokens/s (source) | Notes/h (≈, est.) | Price (≈, list) |
|---|---|---|---|---|
| **Data centre / enterprise** |  |  |  |  |
| NVIDIA H200 SXM | 141 GB · 4.8 TB/s ([NVIDIA, 2024](#ref-nvidia-2024)) | measured as notes per hour (this study; BF16, 24 parallel requests; adapter with S1, 40,000–47,000 with the controls) | ≥ 98,000 | $5.50/h rented |
| **Small or medium enterprise (SME, ≈ 10 users)** |  |  |  |  |
| Mac Studio M5 Ultra | 96–512 GB · 1.2 TB/s | no measurement found; est. 100–150 | ≈ 3,000 | from $5,499 (96 GB); 512 GB $22,299 ([TechRepublic, 2026](#ref-techrepublic-2026)) |
| Workstation RTX 5080/4090 | 16–24 GB · ~1 TB/s | ≈ 130 (RTX 5080; [llamaperf, 2026](#ref-llamaperf-2026)) | ≈ 3,000 | ≈ $2,000–4,000 |
| AMD Ryzen AI Max+ 395 | 128 GB · 256 GB/s | 73–80 ([llamaperf, 2026](#ref-llamaperf-2026)) | ≈ 1,700 | ≈ $2,000–4,000 |
| AMD Ryzen AI Max 400 | 192 GB · ~273 GB/s | as above (bandwidth-bound) | ≈ 1,700 | announced |
| NVIDIA DGX Spark | 128 GB · 273 GB/s | 42–61 ([llamaperf, 2026](#ref-llamaperf-2026)) | ≈ 1,500 | $4,699 ([NVIDIA, 2026](#ref-nvidia-2026)); $6,950 reported later ([OpenClawDC, 2026](#ref-openclawdc-2026)); launch $3,999 |
| **Consumer** |  |  |  |  |
| Laptop / mini-PC | 16–32 GB · ~100 GB/s | est. 10–20 | ≈ 300 | existing device |

Bandwidth, not memory size, separates the options for this task: the Mac Studio and gaming GPUs offer four to five times the bandwidth of the DGX Spark and the AMD boxes, whose large memory only pays off for much larger models ([Apple, 2026](#ref-apple-2026); [NVIDIA, 2025](#ref-nvidia-2025); [Tom's Hardware, 2026](#ref-tom-s-hardware-2026)). At a few hundred notes a day, the GPU and SME tiers need minutes and a laptop about an hour. Training is different: LoRA training wants a data-centre GPU for a short time (20 minutes here). A sensible split is to train occasionally in the cloud or data centre and to run the model on site.

### 4.7. Quantisation, and the alternative of a larger model

Quantisation stores weights with fewer bits – 8 or 4 instead of 16. The model becomes smaller and, because generation is bandwidth-bound, *faster*. But rounding shifts the model's internal probabilities, so some answers close to a decision boundary flip – typically between neighbouring classes; greedy decoding at temperature 0 does not prevent this, and identical outputs across implementations are not guaranteed. For Qwen3, [Zheng et al. (2025)](#ref-zheng-2025) found 8-bit weight quantisation near lossless and a clear loss at 4 bit (Qwen3-8B on the general-knowledge benchmark MMLU 74.7 → 69.3 with AWQ at 4 bit and group size 128, 73.4 with GPTQ), with large differences between methods and settings (the calibrated methods AWQ and GPTQ lose less than simple rounding). A narrow extraction task may suffer less: a clinical extraction study reported a one-point loss for Qwen3-30B-A3B at 4 bit (95.1 → 94.1 %; [Saukkoriipi et al., 2026](#ref-saukkoriipi-2026)). The deterministic controls (D-AiQC: S1, S4) are unaffected by quantisation; classification may lose some points, and an adapter trained on the BF16 model should be re-measured on the quantised base and, if it loses accuracy, re-trained on it (QLoRA, [Dettmers et al., 2023](#ref-dettmers-2023)).

This opens two deployment strategies worth comparing: **(A) small and trained** – Qwen3-8B with a task adapter in BF16 or 8 bit (9–16 GB) on edge hardware in the plant; **(B) larger and quantised** – a dense 14–32 B model at 8 bit (15–33 GB) on a site or company server, prompted or with an adapter, shared by several tasks. Size alone was not an advantage in our data: the mixture-of-experts Qwen3-30B-A3B, with ~3 B parameters active per token, was *not* better than the dense 8B model (pre-study 94.2 vs 95.7 %; dev 92.8 vs 94.6 %). Dense larger models were not tested. Strategy A reached 98 % here on a rented H200, not yet on edge hardware; whether B reaches it without training, or exceeds it with training, is open (§6).

### 4.8. A conventional classifier: no replacement, but a second opinion

The classifier answers a question that earlier versions of this report had left open: what does the generative model add over a classic encoder trained on the same notes? On known causes, little – 99.2 against 99.4 %. On new causes, a lot – 88.9 against 97.8 %, and the classifier is confidently wrong, so its confidence cannot decide which notes it may keep. Dev hid this (95.7 %). A likely reason is that dev notes were written by the same models as the training notes and the test notes by others, so the classifier may have partly learnt the writers' style; but new writers alone did not hurt it (99.2 % on seen families, also written by other models), and dev holds only 15 families, so writer style and the choice of families cannot be separated here. Two lessons follow. First, a cheap model in front of an expensive one needs a test on new causes *and* new writers before it is trusted with the easy cases. Second, two different models that err differently make a useful pair: where they agreed, the class was almost always right here; where they disagree, a person should look first. The rule is easy to audit – no confidence threshold, only the two predicted classes, one extra check per note by a small model on a CPU. It prioritises review; it does not replace it: seven notes in 900 were wrong in the same way for both models, the analysis rests on only 20 model errors and covers the class only, and in GMP use every record still needs the review the quality system requires.

### 4.9. Regulatory position

The draft Annex 22 ([European Commission, 2025](#ref-european-commission-2025); consultation closed in October 2025, not adopted as of December 2026) covers static models with deterministic output in critical GMP applications, those with a direct impact on patient safety, product quality or data integrity. As drafted, generative models and large language models should not be used in critical applications; in non-critical ones, a qualified person stays responsible for the output (human in the loop). The EMA has since collected expert evidence for the guidance in a multistakeholder workshop (30 June – 1 July 2026; [EMA, 2026](#ref-ema-2026)), following consultation feedback that supported potentially enabling technologies such as generative AI; the final text may differ from the draft. The set-up studied here therefore keeps the language model in a preparing role: it proposes a record, a person decides (§2.1). The parts that protect data integrity are deterministic code – candidates, per-note schema and grounding check (S1, S4) – not the model, and every run is scored by code against fixed reference labels. The fine-tuned classifier is the kind of static, deterministic model the draft addresses for critical use – being deterministic does not make it acceptable by itself – and it was the weaker model on new causes (§4.8); as a second opinion it adds a check without taking the decision. Whether deviation triage counts as critical depends on how its output is used in a plant's quality system; a person in the loop is one risk control, not an exemption. That classification, and the validation of the whole system, are outside this study: it reports results on synthetic data and does not establish regulatory acceptability, GMP compliance or validation for production use.

### 4.10. Limitations

- **Synthetic silver data.** Notes are model-written from generator-assigned labels; the author reported spot checks of at least 50 notes without a label error, but they were informal, not recorded note by note and are not part of the frozen MANIFEST, so no error rate can be given. Unresolved label errors could shift close comparisons, as the next point shows. Real plant notes are messier and may contain causes outside the 150 families.
- **The hosted comparison depends on one label ruling.** On unseen families the +1.2-point difference to the hosted reference rests on family MI24: 14 of the reference model's 31 wrong classes fell there, on notes whose 20 labels the independent checker disputed and a family ruling, written before the results, kept as material issues. The reference model followed the prompt's rule that two open causes mean *uncertain_review* on most of these notes, and so did the blind second reviewer on the 12 that name a recently replaced sampling valve. With those 12 labelled *uncertain_review* the difference is −1.0 (CI −3.5 to +1.3) and the adapter's gain on top of the controls falls from +2.3 to +1.9 (CI −0.1 to +4.7); the training gain over the prompted set-up holds (+3.1, CI +1.4 to +5.8). Neither ordering against the hosted reference is beyond noise. The ruling was kept because changing it after the results would be post hoc; five labels whose ruling did not meet its own condition, or which the note contradicted, were corrected (§2.2).
- **Rented GPUs, not plant hardware.** All Qwen3-8B runs used rented cloud GPUs; accuracy and speed on on-site hardware were not measured.
- **Many comparisons.** Many set-ups and contrasts were compared with nominal 95 % intervals and no multiplicity correction; except for the pre-registered cascade, comparisons are exploratory.
- **Dev shares writers with training.** All tuning decisions were made on dev, whose notes come from the training writers; dev figures are therefore likely optimistic (§4.8), and the claims of this report rest on the two test sets, which are separated by writer.
- **One base model, one seed per adapter.** Variance between training runs was not measured; differences of one point between adapters on dev are within noise.
- **Near the ceiling.** On seen families all improved set-ups scored 99.4–100 %; the test cannot separate them.
- **Added baselines.** The bare, schema-only and examples-only runs were added after the main run and ran on an L40S instead of the H200 (same model snapshot, vLLM version and temperature 0). Results are comparable but not guaranteed bit-identical across GPUs.
- **Throughput** on the H200 was measured at 24 parallel requests with the retrieval on a workstation; it is a lower bound, not a capacity figure. Other hardware figures are published measurements or estimates.
- **Classifier arm added later.** The test sets were used a second time for the classifier (§2.7); its threshold and combinations were pre-registered before that run, the reading as a checker (§3.6) is exploratory. One seed, one encoder; a larger encoder or training data from more writers could close part of the gap.
- **Hosted reference.** Inkling-2-Small ([Thinking Machines Lab, 2026](#ref-thinking-machines-lab-2026)) ran zero-shot only; other prompt variants could score higher.
- **Repeatability not measured.** Each test set-up ran once at temperature 0; whether batched GPU inference changes rare answers between runs was not tested.
- **No independent human review.** Labels, rulings and analysis were checked by the author and by models only; the blind second review of the disputed labels was made by a language model, and the five corrections were decided in an AI-assisted session on the author's delegation (§2.2). No second person has reviewed them.

## 5. Conclusion

Within the limits of this study – synthetic data, one base model and one training run per variant – the results indicate that the performance and reliability of a small open model on a narrow GMP extraction task can be improved substantially, and that task-specific training alone is not enough: it has to be combined with deterministic AI quality controls in code (D-AiQC).

Four observations from this benchmark, offered as design hypotheses for similar tasks:

**First, separate the two error types** and give each its own remedy: training or examples for the class, code for the values. A per-note schema over code-extracted candidates and a grounding check left no invented value that the scorer could find, on every model tested; whether the values are right and complete still needs its own checks.

**Second, train in the format you deploy**, with enough data: 2,756 notes from 90 families in the pipeline input format turned a losing adapter (pre-study) into the best Qwen3-8B set-up tested, 97.8 % on unseen causes (with S1 candidates) at a third of the prompt length – on par with the hosted reference, and +3.7 points over the prompted model, a gain that holds under the alternative label ruling for the one family with disputed labels (+3.1). On top of the same controls, the adapter's own gain was +2.3 points with a 95 % interval that includes zero; a follow-up study should test it.

**Third, measure each control one by one**, paired, with intervals over the real sampling unit: two plausible controls (self-consistency, miss screen) cost money and gave nothing on dev.

**Fourth, a conventional classifier is a second opinion, not a substitute.** Trained on the same notes, it fell clearly behind the trained language model on new causes, but where both agreed the class was almost always right, and most of the model’s remaining errors were among the disagreements: use agreement to decide where a person looks first, not to skip review.

A practical candidate for the next phase is Qwen3-8B + task adapter + S1 + S4: the shortest prompt and one model call for most notes. Its parts were tested – adapter + S1 on the test sets (97.8 %, 0.8 % invented values, all non-verbatim quotes), adapter + S1 + S4 on dev (97.8 %, none) – but the combination itself still has to be confirmed on fresh test data, and on the hardware a plant would use. The GPU time for training cost under two dollars.

## 6. Outlook

Controlled experiments of this kind, in which quality controls and training are added one at a time and measured in pairs, yielded insights that are directly useful for the use of small language models in GMP. Further insights can be expected from extended and differently designed experiments, in particular in the following directions:

1. **The candidate on fresh data.** Adapter + S1 + S4 on a new held-out test set, reporting accuracy, per-class errors, omitted and wrong-but-present values next to invented ones.
2. **Real notes.** A sample of anonymised real deviation notes, labelled by QA, as the decisive test; plus a recorded, note-by-note review of the 100-note silver sample, to turn the informal error bound into a measured rate.
3. **Quantisation.** The chosen adapter at 8 and 4 bit (AWQ, GPTQ; QLoRA re-training) on the same test sets.
4. **Strategy B.** Dense Qwen3-14B and -32B at 8 bit, prompted and with an adapter, against strategy A.
5. **Edge hardware.** Throughput and accuracy on one SME machine (e.g. Mac Studio or a 24 GB GPU) instead of estimates.
6. **Seeds and learning curve.** Three seeds for the best set-up; 500 / 1,000 / 2,000 / 2,756 notes to find where the gain levels off.
7. **Two-model check in operation.** The classifier as a second opinion (§3.6, §4.8) on real notes, with sampled review of agreed records to confirm the agreement accuracy, and training data from more writers.
8. **Closed loop.** QA corrections as new training data, re-trained periodically under change control.

## Data and code availability

Data set v2.1 (train, dev and both test sets, with SHA-256 checksums in `MANIFEST.json` and the five label changes in `CHANGELOG.md`) is public under CC BY 4.0 in the repository github.com/tangozwo-max/pharma40research, folder `papers/2026-01-deviation-triage-small-model/data/v2.1/`, together with this article, the owner rulings (`data/rulings.json`) and the frozen data set v2, on which versions up to 1.24 were scored. Generator, cause families, prompts, runner, scorer, the GPU session kit and all run outputs are available from the author on request. The classifier arm (training and analysis scripts, pre-registration, predictions) is available on request as well. Adapter and classifier weights are not published; with the training script they can be re-trained in about 20 minutes on one H200. The test notes include text written in commercial chat services (Table 1); they are published for evaluation, and their providers' terms may restrict using them to train other models.

## Version note

**Version 1.25** (7 December 2026) scores every test result on data set v2.1 instead of v2: five test labels were corrected after a blind second review (§2.2), and all numbers were recomputed by the scoring scripts from the unchanged model outputs; no model was run again. Table 7 now ends with the sensitivity analysis for the MI24 ruling. Headline changes on unseen families: T1 98.2 → 97.8 %, R 96.8 → 96.6 %, T1 − R +1.4 → +1.2, T1 − M4 +3.9 → +3.7; the hosted comparison remains on par, and under the alternative MI24 ruling its sign turns (−1.0), still within noise.

## Author contributions and use of AI

Conceptualisation, research questions and experimental design: A. Cancemi, who conceived the study and its approach of a small model improved by switchable quality controls and task-specific training. Decisions on data, label rulings and the final test configuration were made by the author. Generative AI (Claude, Anthropic, used in Claude Code) assisted under the author's direction with implementing code, running the experiments, statistical analysis and drafting this report. A pre-publication review of version 1.22 was AI-assisted as well; version 1.23 follows its corrections. Version 1.24 adds a label sensitivity analysis from an AI-assisted audit of the published data (§3.4, §4.10). For version 1.25 the author delegated the decision on the disputed labels; it was taken in an AI-assisted session after a blind second review by a language model (§2.2). The author reviewed the content up to version 1.24; the changes of version 1.25 have not yet been reviewed by the author. Synthetic notes were written by the language models named in §2.2. Compute: Nebius AI Cloud and Nebius Token Factory; DeepSeek API.

## References

<a id="ref-apple-2026"></a>Apple (2026) *Mac Studio – technical specifications*. Available from: https://support.apple.com/128107 [Accessed 23 November 2026].

<a id="ref-bucher-and-martini-2024"></a>Bucher, M.J.J. and Martini, M. (2024) *Fine-tuned ‘small’ LLMs (still) significantly outperform zero-shot generative AI models in text classification*. arXiv:2406.08660. Available from: https://arxiv.org/abs/2406.08660 [Accessed 27 November 2026].

<a id="ref-cancemi-2026"></a>Cancemi, A. (2026) *Experiment 1|26: fine-tuning or prompting for GMP deviation triage*. Unpublished technical report, pharma|40; summary in the pharma|40 plant help, chapter 11. Available from: https://pharma40.de [Accessed 24 November 2026].

<a id="ref-dettmers-2023"></a>Dettmers, T., Pagnoni, A., Holtzman, A. and Zettlemoyer, L. (2023) ‘QLoRA: efficient finetuning of quantized LLMs’, *Advances in Neural Information Processing Systems*, 36. Available from: https://arxiv.org/abs/2305.14314 [Accessed 23 November 2026].

<a id="ref-devlin-2019"></a>Devlin, J., Chang, M.-W., Lee, K. and Toutanova, K. (2019) ‘BERT: pre-training of deep bidirectional transformers for language understanding’, *Proceedings of NAACL-HLT 2019*, pp. 4171–4186.

<a id="ref-efron-and-tibshirani-1993"></a>Efron, B. and Tibshirani, R.J. (1993) *An introduction to the bootstrap*. New York: Chapman & Hall.

<a id="ref-european-commission-2011"></a>European Commission (2011) *EudraLex Volume 4, Annex 11: computerised systems*. Brussels: European Commission. Available from: https://health.ec.europa.eu/system/files/2016-11/annex11_01-2011_en_0.pdf [Accessed 24 November 2026].

<a id="ref-european-commission-2025"></a>European Commission (2025) *EudraLex Volume 4, Annex 22: artificial intelligence (draft for public consultation, July 2025; consultation closed 7 October 2025)*. Brussels: European Commission.

<a id="ref-ema-2026"></a>European Medicines Agency (2026) *Good manufacturing practice: multistakeholder workshop on expert contributions to artificial intelligence guidance development (Annex 22)*, 30 June – 1 July 2026. Available from: https://www.ema.europa.eu/en/events/good-manufacturing-practice-multistakeholder-workshop-expert-contributions-artificial-intelligence-guidance-development-annex-22 [Accessed 3 December 2026].

<a id="ref-fda-2018"></a>FDA (2018) *Data integrity and compliance with drug CGMP: questions and answers – guidance for industry*. Silver Spring, MD: U.S. Food and Drug Administration. Available from: https://www.fda.gov/media/119267/download [Accessed 24 November 2026].

<a id="ref-he-2023"></a>He, P., Gao, J. and Chen, W. (2023) ‘DeBERTaV3: improving DeBERTa using ELECTRA-style pre-training with gradient-disentangled embedding sharing’, *International Conference on Learning Representations*. Available from: https://arxiv.org/abs/2111.09543 [Accessed 26 November 2026].

<a id="ref-hu-2022"></a>Hu, E.J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L. and Chen, W. (2022) ‘LoRA: low-rank adaptation of large language models’, *International Conference on Learning Representations*. Available from: https://arxiv.org/abs/2106.09685 [Accessed 23 November 2026].

<a id="ref-kwon-2023"></a>Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C.H., Gonzalez, J.E., Zhang, H. and Stoica, I. (2023) ‘Efficient memory management for large language model serving with PagedAttention’, *Proceedings of the 29th Symposium on Operating Systems Principles*, pp. 611–626.

<a id="ref-liu-2022"></a>Liu, J., Shen, D., Zhang, Y., Dolan, B., Carin, L. and Chen, W. (2022) ‘What makes good in-context examples for GPT-3?’, *Proceedings of Deep Learning Inside Out (DeeLIO 2022)*, pp. 100–114.

<a id="ref-llamaperf-2026"></a>llamaperf (2026) *Qwen3 benchmarks: tokens per second by GPU*; *AMD Strix Halo 128GB local LLM performance*. Community measurements. Available from: https://llamaperf.com/model/qwen3 and https://llamaperf.com/gpu/strix-halo-128gb [Accessed 23 November 2026].

<a id="ref-mangrulkar-2022"></a>Mangrulkar, S., Gugger, S., Debut, L., Belkada, Y., Paul, S. and Bossan, B. (2022) *PEFT: state-of-the-art parameter-efficient fine-tuning methods*. Available from: https://github.com/huggingface/peft [Accessed 23 November 2026].

<a id="ref-mcnemar-1947"></a>McNemar, Q. (1947) ‘Note on the sampling error of the difference between correlated proportions or percentages’, *Psychometrika*, 12(2), pp. 153–157.

<a id="ref-mhra-2018"></a>MHRA (2018) *‘GXP’ data integrity guidance and definitions*, revision 1. London: Medicines and Healthcare products Regulatory Agency.

<a id="ref-nvidia-2024"></a>NVIDIA (2024) *NVIDIA H200 Tensor Core GPU*. Available from: https://www.nvidia.com/en-us/data-center/h200/ [Accessed 23 November 2026].

<a id="ref-nvidia-2025"></a>NVIDIA (2025) *NVIDIA DGX Spark*. Product page. Available from: https://www.nvidia.com/en-us/products/workstations/dgx-spark/ [Accessed 24 November 2026].

<a id="ref-nvidia-2026"></a>NVIDIA (2026) *2/23/2026 price change announcement*. NVIDIA Developer Forums. Available from: https://forums.developer.nvidia.com/t/2-23-2026-price-change-announcement/361713 [Accessed 23 November 2026].

<a id="ref-openclawdc-2026"></a>OpenClawDC (2026) *DGX Spark price (November 2026): $6,950 list, every GB10 box*. Available from: https://openclawdc.com/gear/dgx-spark/ [Accessed 23 November 2026]. Secondary source; not confirmed on NVIDIA's store page.

<a id="ref-openrouter-2026"></a>OpenRouter (2026) *Qwen3 8B – pricing*. Available from: https://openrouter.ai/models/qwen/qwen3-8b-04-28 [Accessed 23 November 2026].

<a id="ref-qwen-team-2025"></a>Qwen Team (2025) *Qwen3 technical report*. arXiv:2505.09388. Available from: https://arxiv.org/abs/2505.09388 [Accessed 23 November 2026].

<a id="ref-saukkoriipi-2026"></a>Saukkoriipi, M., Hernandez, N., Sahlsten, J., Kaski, K. and Arponen, O. (2026) *Automating clinical information retrieval from Finnish electronic health records using large language models*. arXiv:2603.26434. Available from: https://arxiv.org/abs/2603.26434 [Accessed 24 November 2026].

<a id="ref-techrepublic-2026"></a>TechRepublic (2026) *Apple's 512GB Mac Studio now costs $22,299*. Available from: https://www.techrepublic.com/article/news-apple-mac-studio-512gb-ram-price-specs/ [Accessed 23 November 2026].

<a id="ref-thinking-machines-lab-2026"></a>Thinking Machines Lab (2026) *Inkling-2-Small*. Hosted model, used via Nebius Token Factory (model id `thinkingmachines/Inkling-2-Small`), 23 November 2026.

<a id="ref-tom-s-hardware-2026"></a>Tom's Hardware (2026) *AMD Ryzen AI Max 400 ‘Gorgon Halo’ packs up to 192GB of unified memory*. Available from: https://www.tomshardware.com/pc-components/cpus/amd-ryzen-ai-max-400-gorgon-halo-packs-up-to-192gb-of-unified-memory-refreshed-apu-uses-zen-5-and-rdna-3-5-and-can-clock-up-to-5-2-ghz [Accessed 23 November 2026].

<a id="ref-typingmind-2026"></a>TypingMind (2026) *LLM usage cost estimator – Qwen3 8B (SiliconFlow)*. Available from: https://custom.typingmind.com/tools/estimate-llm-usage-costs/siliconflow/qwen3-8b [Accessed 23 November 2026].

<a id="ref-wang-2023"></a>Wang, X., Wei, J., Schuurmans, D., Le, Q., Chi, E., Narang, S., Chowdhery, A. and Zhou, D. (2023) ‘Self-consistency improves chain of thought reasoning in language models’, *International Conference on Learning Representations*. Available from: https://arxiv.org/abs/2203.11171 [Accessed 23 November 2026].

<a id="ref-willard-and-louf-2023"></a>Willard, B.T. and Louf, R. (2023) *Efficient guided generation for large language models*. arXiv:2307.09702. Available from: https://arxiv.org/abs/2307.09702 [Accessed 23 November 2026].

<a id="ref-zheng-2025"></a>Zheng, X., Li, Y., Chu, H., Feng, Y., Ma, X., Luo, J., Guo, J., Qin, H., Magno, M. and Liu, X. (2025) *An empirical study of Qwen3 quantization*. arXiv:2505.02214. Available from: https://arxiv.org/abs/2505.02214 [Accessed 23 November 2026]. A journal version appeared in *Visual Intelligence* (2026), doi:10.1007/s44267-026-00114-4; the figures quoted here are from the preprint.
