# ECHO — Reviewer Feedback

*An honest, reviewer-style audit of the ECHO manuscript (`paper/main.tex`) and the
supporting codebase (`src/`, `run.py`), conducted against the code as shipped.*

**Overall recommendation: Major revision.** The project is unusually self-aware and
carries real methodological machinery (patient-grouped splitting, a leakage-independence
audit, effective-number weighting, an exactly-invertible conditional flow, and equal-budget
baseline scaffolding). Its honesty posture — reporting a negative ablation, disclosing
weak labels — is genuinely a strength and should be preserved. But the manuscript as written
makes several claims that the shipped code contradicts, and two of the paper's headline
results (the ablation "isolation" argument and the latent-space silhouette) do not survive
contact with the implementation. None of the required fixes need new compute; they are
corrections of description, scoping, and disclosure, plus one figure regenerated from numbers
already in the paper.

The findings below are grouped by severity. Each cites the exact file and line so it is
independently checkable.

---

## Major issues

### M1. The four-way ablation cannot test what the paper says it tests, and its figure contradicts its table

Two problems compound here.

**(a) The CINN cannot affect the forward classifier by construction.** `config.py:224` sets
`FLOW_BLEND = 0.0`, and `models.py:317-321` *hard-asserts* it. The cancer logits are a pure
function of the trunk/fusion (`models.py:309-316`); the flow's output feeds only the auxiliary
heads (`models.py:332-352`, `aux_in = torch.cat([trunk, flow_density])`), never the cancer
head. Therefore "adding" or "removing" the CINN provably cannot change the subtype prediction.
The paper's claim (abstract; §V-C; contribution 3, `main.tex:79-82, 237-241, 627-640`) that a
four-way ablation *shows* the invertible component does not improve forward accuracy — offered
as "evidence of a correctly isolated architecture" — is circular. The null is guaranteed by the
code, not discovered by experiment.

**(b) The shipped ablation figure contradicts Table I.** `paper/t5_ablation_summary.png`
plots Full ≈ YOLO+CNN ≈ 0.94 macro-F1 (identical, exactly as the flow-isolation guarantee
requires) and the two branch-zeroed configs (CNN+CINN, YOLO+CINN) at **≈0.10** macro-F1.
Table I (`main.tex:615-625`) instead reports 0.873 / 0.926 / **0.939 (bolded best)** / 0.898
and the abstract calls them a "narrow, overlapping band … statistically indistinguishable."
The figure and the table describe **different experiments**: the figure is the inference-only
branch-masking of a single checkpoint (`paper_experiments.py:563` states this verbatim: "This
is an inference-only ablation on one full checkpoint"), whereas the table's numbers are only
self-consistent if the four variants were *separately trained* (`src/ablation.py`). Shipping
the inference-masking figure next to the trained-variant table is self-refuting: it presents
CNN+CINN as both the best (table) and near-zero (figure).

**Fix (no compute):** (1) State that the flow is isolated from the forward classifier *by
construction* (detached trunk + `FLOW_BLEND=0`), so forward accuracy is invariant to the flow
by design; the trained-variant spread (−0.053, CI crossing 0) then merely confirms noise,
consistent with that design. Drop "evidence of a correctly isolated architecture." (2) Rename
it a **feature-branch** ablation (it varies the YOLO/CNN branches, not the CINN). (3) Replace
`t5_ablation_summary.png` with a bar chart generated from the Table I numbers so figure and
table agree, and strip the leaked "C2" title.

### M2. The latent-space silhouette (the paper's central *positive* result) is partly circular

The silhouette 0.75 (abstract; contribution 3; §V-D; Discussion) is computed on latent codes
extracted as `z, _ = model.flow.forward(trunk, y)` where `y = batch["cancer"]` is the
**ground-truth label** (`paper_experiments.py:1003-1006`). `ConditionalFlow.forward(x, y)`
conditions every coupling layer on `cond_net(label_embed(y))` (`models.py:132-144`). So the
codes whose class-separation is being measured were themselves produced by injecting the true
class. Points with the same label cluster in part because the transform was told the label.
The paper presents this as evidence that "cell identity is largely recoverable from latent
geometry" (`main.tex:668-673`) — but a label-conditioned code cannot support a claim about
label-*free* recoverability.

Worse, the honest control is already computed and silently discarded: `_collect_flow_latents`
also returns the label-free `trunk` embeddings (`paper_experiments.py:1008, 1140`), but the
silhouette is never computed on them. If `silhouette(trunk) ≈ silhouette(z)`, the flow adds
nothing; if `silhouette(z) ≫ silhouette(trunk)`, the gap is the label-conditioning artifact.
A further reason to expect the former: the coupling layers zero-initialize to the identity
(`models.py:87-88`), and the flow is trained with a small NLL weight (0.05) on a *detached*
trunk, so it plausibly stays close to the identity — in which case `z ≈ trunk` and the
reported latent silhouette is essentially the encoder's own separation, re-exposed, not a
property the flow contributes.

**Fix (no compute for the honesty edit; ~10 cheap inference-only lines to strengthen):**
Retract the silhouette as *evidence of learned structure* or explicitly caveat that the codes
are label-conditioned and the number is an upper bound. Relocate the flow's contribution to
what is genuinely non-circular: **exact invertibility** (round-trip ≈1e-8, `src/inverse.py`, a
property guaranteed by the coupling construction) and **class-conditional generation /
counterfactual label-shift** (`inverse.py:sample_by_class`, `label_shift_table`). Optionally
add the trunk-baseline silhouette column to `run_c5_latent_space` for reviewers who re-run.

### M3. The architecture description does not match the implemented model

Multiple concrete, checkable mismatches between §III/Fig.1 and the code:

| Paper says | Code is | Evidence |
|---|---|---|
| Flow conditioned on 25-dim morphological prior **c** (Eq. 1, §III-D) | Flow conditioned on a learned embedding of the **subtype label** `label_embed(y)`; **c** is all zeros and only added to the trunk, never reaching the flow | `models.py:132-144, 203, 279`; `labels.py:59-62` returns `np.zeros(25)` |
| "compact YOLO-style detection front-end … localizes the cell … detection embedding" (§III-B), cites Redmon2016 | A plain 4-layer conv encoder (`MorphBranch`) with no detection, no boxes, no region proposal; the README itself says "Not a YOLO detector" | `models.py:18-38`; `README.md:41-42` |
| "Deep Residual CNN comprising four residual block layers, each with SE attention," cites Madan2020 for SE | Stock `torchvision.efficientnet_b0` (ImageNet); no authored residual blocks; Madan2020 is a differentiation-therapy paper, not the SE paper (Hu et al. 2018) | `models.py:52-56` |
| "detached copy of the **512-dimensional** feature trunk" (§III-C/E) | Trunk is **256-dim** (`TRUNK_DIM=256`); 512 is the pre-fusion EfficientNet projection width | `config.py:204-206` |

Because every image is a pre-cropped, centered single cell, there is genuinely no detection
stage to describe. **Fix (all writing):** correct Eq. (1) to condition on the label embedding;
state the 25-dim prior is disabled/zeroed in all reported runs; rename the "YOLO" module to a
convolutional morphology branch and drop/soften the Redmon citation; call the encoder
EfficientNet-B0 and fix the SE citation; correct 512→256.

### M4. Class is confounded with dataset-of-origin (a domain/scanner shortcut is not excluded)

Each evaluated class is supplied by a single, distinct source: **Healthy** from Matek-19
controls, **ALL** from the C-NMC corpus, **MDS** from a bone-marrow dataset
(`main.tex:279-281`; `config.py:142-147`; `cancer_corpus.py`; `data/datasets.json`). These
sources differ in scanner, magnification, stain, and specimen type (peripheral-blood smear vs
bone-marrow aspirate). A model reading raw pixels can therefore separate the classes by
**acquisition domain** rather than cell morphology, and the same confound trivially inflates the
latent silhouette. The patient-level leakage audit (`main.tex:576-581`) gives *zero* protection
here — it checks identifier overlap, not domain, and the confound sits at the dataset level,
perfectly aligned with the label. The repo even ships a source-probe tool (`run.py
shortcut-audit`) that is designed to detect exactly this, but no result is reported.

This is arguably the most consequential scientific limitation and it is currently **not
mentioned** in the manuscript. **Fix (no compute):** add a prominent limitation stating class
is confounded with dataset-of-origin, that a domain shortcut cannot be excluded, and that
reported F1/silhouette may reflect acquisition domain; report the source composition of each
class; temper "morphology"/"class-structured" language throughout.

### M5. "Diagnosis-supported" is overstated — really only Healthy vs ALL is diagnosis-sourced

The abstract and §II-B rest the entire scoping argument on three "diagnosis-supported" classes
and state "the C-NMC leukemia corpus, the single dataset carrying diagnosis-sourced labels"
(`main.tex:302-304`). But MDS survives the diagnosis filter only because the manifest tags the
bone-marrow export with `label_source=diagnosis`, `default_label=MDS`, `confidence=1.0`
(`data/datasets.json`, dataset `mds_bone_marrow`) — i.e., a **folder-default** label promoted to
"diagnosis" status, not a per-image clinical diagnosis. This contradicts the paper's own
"single dataset" sentence and the repo's docs (`README.md:18`; `METHODOLOGY.md:32-33`, which
call bone marrow a weak morphology prior). Relatedly, the bone-marrow source has **no patient
IDs**, so the "strictly patient-level split, zero overlap" claim is vacuous for MDS — its split
is effectively per-image. And MDS is not recognized from per-cell "dysplastic morphology"
(`main.tex:666-672`): the label is a dataset default, so the biological interpretation of the
MDS silhouette is unsupported.

**Fix (no compute):** either (a) honestly state MDS's "diagnosis" status is a manifest
assignment of a folder default, drop the "single dataset" sentence, and disclose the missing
patient IDs; or (b) reclassify MDS as weak/morphology (consistent with the README), which would
leave the honestly-diagnosis-supported problem as C-NMC Healthy-vs-ALL. At minimum, scope the
patient-level leakage claim to C-NMC.

### M6. Reproducibility: headline numbers are not backed by any shipped artifact

Every reported number (macro-F1, silhouette, per-class F1, CIs) is read from `results_*/`
directories that are gitignored and absent; nothing in the repo reproduces or substantiates a
single figure. Compounding factors: results are from a **single seed** (per-class F1 = 1.00 on
n ≈ 25); the shipped config sets `SAMPLE_FRACTION = 0.25` (`config.py:288-290`), subsampling
patients to 25%, which is never disclosed and worsens the tiny-support problem; there is **no
dataset-split table** with per-class patient/image counts (despite `CLAIMS_TO_FIX.md` #3
demanding one); and the "strong, competitive ResNet-50/EfficientNet baselines" (§III-I,
Conclusion) have **no number anywhere** and no invoked training path in `run.py`.

**Fix (no compute):** commit the exact metrics CSV/JSON the tables and figures were built from
(`ablation_table.csv`, `latent_separation.csv`, per-class metrics, `calibration_summary.csv`,
`dataset_stats.json`) plus `run_config.json` (seed, git commit, library versions are already
captured by `dump_run_config`, `config.py:54-74`); add the dataset-split table with the real
n = 25/94/25; disclose the sampling fraction and the single seed next to the 1.00 F1; and
either report baseline numbers or remove the comparative claim.

---

## Minor issues (fixable by editing text or one figure caption)

1. **Preprocessing resolution.** §III-A and Fig.1 say 84×84; `config.py:88` sets
   `IMAGE_SIZE = 224`. Reconcile.
2. **OneCycle base LR.** §III-H says "base 1e-4"; with `max_lr=1e-3` and PyTorch's default
   `div_factor=25`, the initial LR is 4e-5 (`train.py`, `config.py:173`). Fix the number or set
   `div_factor=10`.
3. **Compute environment.** §II-C says "Apple M4 GPU via MPS," but the only optimized/AMP path
   and the flow's NaN guards are CUDA-specific (`models.py:124-130`; commit history mentions a
   T4). State the hardware that produced the reported numbers.
4. **"Paired significance test."** §V-C/contributions/conclusion call it a paired significance
   test with a macro-F1-difference CI; the shipped artifact (`ablation.py`→`stats.mcnemar_test`)
   is a McNemar p-value, a different quantity. Name the exact test and make the −0.053 CI
   traceable to a committed artifact.
5. **Confusion-matrix caption.** The caption (`main.tex:600-604`) says ALL/MDS are recovered
   "essentially without error," but the per-class narrative (Healthy precision 0.76) implies the
   errors are ALL→Healthy; align caption with the matrix.
6. **Temperature scaling.** Disclose that T is fit on a class-balanced sub-sample of validation
   with a fixed seed (one-draw point estimate); give the fit-set size.
7. **Auxiliary-label vocabulary.** Severity/prognosis/BMP are deterministic functions of
   subtype (or constant, "Critical" is unreachable); relabel them "subtype-derived
   pseudo-labels," not "disease severity"/"prognosis."
8. **Single-cell vs patient-level diagnosis.** MDS/leukemia diagnosis is population-level;
   scope the clinical claim to per-cell morphological classification (the MIL/patient path is
   disabled).
9. **No related-work section.** Add a short Related Work paragraph for venue fit.
10. **Leaked internal labels in figures.** Strip "C2"/"C5"/"PCA fallback" trial labels from all
    figure titles; disclose the actual 2-D reducer and points-per-class in latent/embedding
    captions.
11. **Coupling description.** §III-E says **c** is concatenated with "the flowing features"; the
    coupling conditions its sub-network on the first partition `z_k^{(1)}` plus the label
    embedding and transforms the second partition. Describe the actual affine-coupling structure.
12. **`CELL_TO_CANCER` heuristic.** Contains clinically indefensible cell-type→diagnosis
    equivalences (`labels.py:20-27`). It is bypassed for the three evaluated classes; state that
    explicitly and soften "the same diagnostic correspondences that hematopathologists use."

---

## Code / reproducibility hygiene

- **Test coverage of the contested logic is missing.** The suite (`tests/`) covers 3-class
  scoping, balanced-eval fallback, flow-detachment, and device guards — good — but nothing
  covers the latent-extraction label dependence (M2), the leakage-independence audit, or the
  ablation invariance (M1). Add cheap, no-training tests: (i) assert
  `flow.forward(trunk, y)` ≠ `flow.forward(trunk, shuffle(y))` (documents the circularity);
  (ii) assert `cancer_logits` are identical with the flow enabled vs disabled (documents M1);
  (iii) unit-test `audit_label_independence` flags severity/prognosis as subtype-derived.
- **`run_c5_latent_space` will silhouette a random-init model** when `allow_random_init=True`;
  stamp such outputs and have the gate refuse them.
- **Dependencies are lower-bound only** and the `umap-learn` path used by the latent figure is
  undeclared; pin the environment (or drop the UMAP branch) so the embedding pipeline is
  reproducible.

---

## What the paper gets right (keep it)

- The **honest, negative-result posture** and the "Methodological Evolution" transparency are a
  real differentiator; do not lose them in revision.
- The **flow is genuinely, exactly invertible** (bijective coupling layers → round-trip ≈1e-8)
  and supports real class-conditional generation and counterfactual label-shift — a legitimate,
  non-circular contribution that should become the flow's headline instead of the silhouette.
- The **leakage-independence audit** (`src/leakage_audit.py`) is a thoughtful, correct piece of
  machinery.
- **Baselines receive an equal training budget in code** (`baselines.py` reuses the same focal
  loss, class weights, sampler, schedule, and epoch count) — the fairness claim is supported;
  it only lacks reported numbers.
- The **hyperparameter reporting is otherwise faithful** (weight decay, batch size, grad clip,
  focal γ, label smoothing, warmup-hold of the flow NLL, loss weights, class-weight β/cap,
  confidence floor, 64-draw split search all match `config.py`).

---

## Summary for the authors

The revision is mostly a matter of making the paper describe the model that actually runs and
scoping the claims to what the data can support. The two hard edits: (1) reframe the ablation as
a by-construction isolation plus a feature-branch study, and make its figure match its table;
(2) demote the label-conditioned silhouette and re-anchor the flow's contribution on
invertibility and conditional generation. The two hard disclosures: the source=class confound
(M4) and the true label provenance (M5). Everything else is text, a caption, a table, one
regenerated figure, and releasing the artifacts. None of it requires retraining.

---

## Changes applied in this revision pass (no compute)

The following were implemented directly against the manuscript and code:

**Paper (`paper/main.tex`, recompiles clean at 8 pages):**
- Architecture description corrected throughout to match the code: the flow is conditioned on
  the subtype-label embedding (Eq. 1, §III-D, Fig. 1), the 25-dim morphological prior is
  disclosed as disabled/zeroed, the encoder is named EfficientNet-B0 (SE citation fixed to
  Hu et al. 2018; EfficientNet cited to Tan & Le 2019), the "YOLO detection front-end" is
  renamed a convolutional morphology branch with no detection claim, trunk dim corrected
  512→256, input size 84×84→224×224, OneCycle base LR corrected, compute environment corrected.
- Ablation (§V-C) reframed as by-construction isolation plus a feature-branch study; the
  self-contradicting `t5_ablation_summary.png` regenerated from the Table I numbers with
  bootstrap-CI whiskers (old figure backed up as `*_OLD_inference_masking.png.bak`).
- Latent claim (§V-D, abstract, contributions, conclusion) re-anchored on exact invertibility
  and conditional generation; the silhouette is reported with an explicit label-conditioning
  caveat and a pointer to the label-free trunk control.
- Source=class confound (M4) and label provenance (M5) added as prominent limitations;
  patient-disjointness scoped to the diagnosis-labeled rows; per-class support `n=25/94/25`
  stated; confusion-matrix caption corrected; single-seed/sampling disclosed.
- Author block updated per request: Adit Rajaram\*, Quang Bui\*, Saharsh Ambati\*, Gokul Hari;
  single Synthica Research Group affiliation; equal-contribution `*` on the first three.

**Code:**
- `run_c5_latent_space` now also computes and writes the label-free **trunk-silhouette
  control** and the latent−trunk gap, and stamps `random_init` (`src/paper_experiments.py`).
- Three regression tests added (`tests/test_regressions.py`, all passing) documenting the
  load-bearing findings: latent codes depend on the conditioning label (M2), forward
  `cancer_logits` are invariant to the flow (M1), and the leakage audit flags subtype-derived
  auxiliary labels.

**Not done (requires compute or new data):** producing a non-circular silhouette from a rerun,
multi-seed confirmation, source-decoupled data to break the M4 confound, and committing the
actual result artifacts — all noted above as the remaining work.
