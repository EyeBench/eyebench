---
title: Tasks & datasets
description: The seven EyeBench prediction tasks and the six eye-tracking datasets they are built on.
---

# Tasks & datasets

EyeBench v1.0 includes **seven prediction tasks** over **six harmonized datasets**.
Each task is a **single-trial prediction problem** from one reader's eye movements
while reading one passage, optionally together with an auxiliary text such as a
question or a claim.

## Reader properties

Predict a property of the reader that does not depend on the text being read.

| Task | Dataset | Type | Target | Leaderboard |
|------|---------|------|--------|-------------|
| **Reading Comprehension Skill** | CopCo | Regression | Continuous comprehension score (1–10) | [:material-podium: Results](../results/copco_rcs.md) |
| **Vocabulary Knowledge** | MECO L2 | Regression | LexTALE vocabulary test score (0–100) | [:material-podium: Results](../results/mecol2_lex.md) |
| **Dyslexia Detection** | CopCo | Classification | Clinically diagnosed dyslexia (yes / no) | [:material-podium: Results](../results/copco_typ.md) |

## Reader–text interactions

Predict something about how this particular reader engaged with this particular text.

| Task | Dataset | Type | Target | Leaderboard |
|------|---------|------|--------|-------------|
| **Reading Comprehension** | OneStop | Classification | Correct answer to a comprehension question | [:material-podium: Results](../results/onestop_rc.md) |
| | SB-SAT | Classification | Correct answer to a comprehension question | [:material-podium: Results](../results/sbsat_rc.md) |
| | PoTeC | Classification | Correct answer to a comprehension question | [:material-podium: Results](../results/potec_rc.md) |
| **Subjective Text Difficulty** | SB-SAT | Regression | Perceived difficulty rating (Likert) | [:material-podium: Results](../results/sbsat_std.md) |
| **Domain Expertise** | PoTeC | Classification | High vs. low domain expertise | [:material-podium: Results](../results/potec_de.md) |
| **Claim Verification** | IITB-HGC | Classification | Correct claim verification judgment | [:material-podium: Results](../results/iitbhgc_cv.md) |

## Datasets

| Dataset | Language | Readers | #Participants | #Words | #Fixations | Tasks |
|---------|----------|---------|--------------:|-------:|-----------:|-------|
| OneStop (Ordinary Reading) | English | L1 | 180 | 19,427 | 1.1 M | Reading Comprehension |
| SB-SAT | English | L1 / L2 | 95 | 2,622 | 263 k | Reading Comprehension, Subjective Text Difficulty |
| PoTeC | German | L1 | 75 | 1,895 | 404 k | Reading Comprehension, Domain Expertise |
| MECO L2 | English | L2 | 1,098 | 1,646 | 2.4 M | Vocabulary Knowledge |
| CopCo | Danish | L1 / L2 / L1 with dyslexia | 57 | 32,140 | 398 k | Reading Comprehension Skill, Dyslexia Detection |
| IITB-HGC | English | L1 / L2 | 5 | 53,528 | 164 k | Claim Verification |

All datasets keep their original licenses. Dataset-specific preprocessing decisions,
such as how missing values and interest-area mismatches were handled, are listed in the
[data notes](../NOTES.md).

## Dataset selection criteria

A dataset is included in EyeBench when it has:

- passage-level texts,
- eye-tracking recorded at **≥ 500 Hz**,
- publicly available raw or fixation-level data, and
- released texts with a gaze–text alignment.

Want to add one? See [Add a model or dataset](../contributing.md#add-a-dataset).
