# Severity-aware classification with referral

The model names the finding, grades it where a clinical scale exists, and gives a range of
grades or refers the image when it is unsure. Background and plan: [research_plan.md](../research_plan.md).

| File | Content |
|---|---|
| `labels.py` | 9 findings, 17 leaves (finding + grade), label sets, link to the original 15 classes |
| `model.py` | Finding × grade model, ordinal and nominal heads, flat 15-class baseline, set loss |
| `data.py` | Folds, label policies, label blurring, transforms, mixed-dataset sampling |
| `frames.py` | Removes the green position box and empty borders; random black corners in training |
| `metrics.py` | QWK, macro-F1, paired group bootstrap, referral, conformal grade ranges |
| `review/form.html` | Offline form for the endoscopist |
| `../scripts/severity/` | `build_manifest.py`, `train.py`, `evaluate.py`, `run_experiments.sh`, `build_review_set.py`, `score_review.py` |

## Protocol, fixed before any training

**Data**

- HyperKvasir (10,553 images, 15 classes): 5-fold cross-validation. Near-duplicates stay in one fold.
- LIMUC: grouped by patient. The 86 official test patients are never used for training or tuning.
- GastroVision: HyperKvasir near-duplicates removed; half of the rest is reserved as an outside test.
- Kvasir-v2 is not used, because most of it is also in HyperKvasir.

**Frames**

- Every model gets cleaned frames. The green position box is in 97% of HyperKvasir cecum images and 2% of
  polyp images, so an untreated model can use it as a shortcut.
- `flat_resnet50_448_raw` (step 2) is trained on untreated frames, to measure the size of this effect.

**Measures**

- Primary: grading agreement (QWK) for UC and for esophagus (z-line, A, B–D), on exact grades,
  pooled over the five test folds.
- Secondary: 15-class macro-F1; error after referring about 5%, 10% and 20%; coverage and width of grade ranges.
- Differences are paired, with 95% intervals from resampling whole duplicate groups or patients.
- Thresholds are set on validation images only. Outside tests are opened once, for the final models.

**Decisive comparisons (step 3)**

| Question | Comparison | Needed to continue |
|---|---|---|
| Does LIMUC help? | `limuc_shared` − `hk_only` | UC QWK interval above 0 |
| Is one shared scale better than a head per dataset? | `limuc_shared` − `limuc_per_source` | UC QWK interval above 0 |
| Are set labels better than dropping or forcing? | `coarse_set` − `coarse_drop`, `coarse_set` − `coarse_force` | UC QWK interval above 0 for both |

The `coarse_*` runs blur the grades of 80% of LIMUC training patients to "0–1" or "2–3", as in a
dataset that records only remission or active disease. HyperKvasir alone has 74 in-between UC
images, too few to answer the third question. All validation and test labels stay untouched.

## Running

```bash
python scripts/severity/build_manifest.py --datasets ../dataset
python -m unittest tests.test_severity -v
FOLDS=0 STEP=3 bash scripts/severity/run_experiments.sh          # shows the commands
FOLDS=0 STEP=3 bash scripts/severity/run_experiments.sh --run    # one fold, to measure the time
python scripts/severity/evaluate.py runs/severity/seed0/hk_only runs/severity/seed0/limuc_shared
```

`train.py` resumes when the same command is run again.

## Endoscopist review

```bash
python scripts/severity/build_review_set.py --datasets ../dataset
python scripts/severity/score_review.py runs/severity/review/key.csv answers_AB.csv answers_CD.csv
```

- Send only `runs/severity/review/endoscopy_review.zip`. Keep `key.csv` private: it holds the dataset labels.
- 112 views of 102 HyperKvasir images: 63 that at least two of the four published models got wrong, 3 with
  near-identical copies filed under other grades, 9 with in-between grades, 27 clear ones; 10 are shown twice.
- The reviewer gives a best answer and any other reasonable answer, without seeing labels or predictions.
- Answers are for analysis only, never for training or settings: these images are in the test folds.
- Hard images were chosen by model errors, so their disagreement is not the error rate of the dataset.

## Known limits

- The cleaned box leaves a black corner. Random black corners in training weaken this clue but do not
  remove it completely. On-screen text is not removed.
- LIMUC and HyperKvasir come from different hospitals and image sizes. A model could recognise the
  dataset instead of the disease; `limuc_per_source` and the outside tests help to reveal this.
- UC grading on HyperKvasir uses Mayo 1–3 only: it has no images labelled exactly Mayo 0.
- Duplicate grouping cannot replace patient IDs, which HyperKvasir does not provide.
- Set labels with grade order and contiguous conformal grade ranges are not new: cite OCP-PLL
  (doi 10.1016/j.media.2026.104399). Its POP-Ord variant still has to be added to the `coarse_*` comparison.
- Ungraded esophagitis images teach "esophagitis or not"; they cannot separate grade A from B–D.
