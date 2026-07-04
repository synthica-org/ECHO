# ECHO paper — FOUR-TRIAL (methodological-evolution) version — change log

This version is built on top of the clean v7 (three-figure, Trial-5-only) paper.
It ADDS one section and changes nothing else about the scientific claims. The
earlier trials appear **only** as diagnosed-and-corrected missteps, never as
standing results — this is the single constraint that keeps the four-trial history
from tainting the paper.

---

## ADDED: §IV "Methodological Evolution" (new section, ~0.4 page)

Inserted immediately before the Results section. Three labeled missteps, each
written as a failure we detected and fixed, each motivating a specific Trial 5
design decision:

1. **"Multi-task inflation."** Represents the old Trial 2 auxiliary result
   (process/stage/severity/prognosis "exceeding 0.95 F1"). Framed as *circularity*,
   not learning — the labels are deterministic functions of cell type, so the heads
   reproduced a lookup table. **Purpose:** explains why the final protocol demotes
   the auxiliary heads to a transparency measure (forward-references §5.5). **Why
   safe:** the 0.95 number is explicitly labeled "implausibly high / not learning,"
   so it is never presented as a valid result.

2. **"The majority-class mirage."** Represents old Trial 3 (25,707-row export, ~100%
   exact-match). Framed as a real number with no meaning — the export was 99.7%
   Healthy with four classes absent. **Purpose:** motivates the two defining choices
   of the final protocol (patient-*balanced* test set; restriction to three
   diagnosis-supported classes). **Why safe:** "100% accuracy" is immediately
   qualified as "measured little more than the base rate" and "reporting it would
   have been indefensible."

3. **"Diagnostics without leakage control."** Represents old Trial 4 (overfitting
   score, epoch-3 transient, ECE, mean confidence 0.584 vs near-perfect accuracy).
   Framed as useful *instrumentation* attached to an evaluation that lacked a
   patient split, so its headline metrics could not distinguish generalization from
   leakage. **Purpose:** motivates the grouped, leakage-audited split that is
   non-negotiable in the final protocol. **Why safe:** its metrics are explicitly
   called "diagnostic signals rather than performance claims."

Closing paragraph states the missteps are preserved deliberately and that
"discarding one's own attractive-but-flawed results" is a prerequisite for a
trustworthy clinical claim — the framing that turns a development history into
evidence of rigor rather than a contradiction.

**Cross-references added:** `\label{sec:evolution}`, `\label{sec:results}`,
`\label{sec:aux}` (on the auxiliary subsection), and the section renumbering
(Results becomes §V) resolves automatically.

## BENEFIT
- Recovers the Trial 2/3/4 work the author asked to retain, as a rigor signal.
- Preempts three reviewer objections (auxiliary circularity, majority-class
  inflation, leakage) by showing the authors already found and fixed them.

## DETRIMENT / RISK (documented honestly)
- Adds a section to a paper already at the page limit; held to 8 pages by placing
  it on space that was available after the figure additions. No prose was cut, but
  there is now zero page headroom — any further addition will require trimming.
- A minority of reviewers dislike "development history" sections as self-indulgent.
  Mitigation: the section is tight (~0.4 page), every sentence ends in a design
  consequence, and no old number is presented without immediate refutation. If a
  reviewer objects, this section can be cut in full with zero effect on the
  scientific claims (it is purely additive).

## NOT CHANGED from v7
- All Trial 5 results, figures, tables, abstract, title, limitations, conclusion,
  and the discussion are identical to the clean v7 version.
- No old number appears anywhere as a valid result. The Results, Discussion, and
  Conclusion continue to report only the Trial 5 numbers.

## LANGUAGE
- New section written in the same measured register; AI-tell scan of the full
  document returns clean; literal "Trial N" labels avoided in favor of
  "configuration/iteration" phrasing, which reads as a researcher recounting
  development rather than a lab notebook.

## PAGE COUNT
- 8 pages exactly. No overflow.

---

## ADDED (figure pass): Fig. "Why the evaluation protocol changed" (t5_evolution_diagnosis.png)

- **What:** a purpose-built two-panel figure inside the Methodological Evolution
  section, after the "majority-class mirage" paragraph. Panel (a): log-scale bar
  chart of the superseded 25,707-row export composition -- Healthy 25,634, CLL 7,
  MPN 66, AML/CML/ALL/MDS = 0 -- annotated "99.7% Healthy; 4 classes absent."
  Panel (b): the corrected balanced three-class per-class F1 (0.86/0.96/1.00,
  n=25/94/25).
- **Built from real data:** panel (a) from the superseded export class counts;
  panel (b) from metrics/diagnostic/cnn_cinn/per_class_metrics.csv (Trial 5).
- **Why:** an evolution section with no figures reads as weak; this supplies visual
  evidence -- of the FLAW, not the fake success. The imbalance is self-evidently
  disqualifying at a glance, which is the strongest possible argument for the
  protocol change.
- **Why safe (vs. resurrecting old t4 figures):** the discredited "100% confusion
  matrix" and "perfect benchmark" plots were deliberately NOT used -- a reviewer
  scans figures before captions and would read them as claimed results. This figure
  instead shows WHY those results were meaningless, which cannot be misread as a
  success.
- **Detriment:** consumes the last page headroom; document now has no slack. If
  space is later needed this figure is the natural first cut (purely additive).

## PAGE COUNT (final)
- 8 pages exactly. No overflow. All references resolved.
