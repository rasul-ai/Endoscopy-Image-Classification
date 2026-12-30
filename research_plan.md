# Research plan after literature review (2023–2026)

> **Status, 30 December 2026:** step 1 (preparation) is done on branch `severity-referral`. Training waits for
> the GPU decision, possibly on 4 January 2027. The protocol in [severity/README.md](severity/README.md) is the
> current version of the experiments. What changed while preparing:
>
> 1. **OCP-PLL has been read in full. The claim survives, but is narrower** (section 5).
> 2. **A shortcut in HyperKvasir.** The green position box appears in 97% of cecum, 99.8% of BBPS 2–3 and 100%
>    of impacted-stool images, but in 2% of polyp and 0% of esophagitis images. Blacking it out dropped the
>    published CGLE model's recall on cecum from 100% to 88% (99 test images); the same black patch on polyps
>    changed nothing. So part of the high score on "easy" classes comes from the box. All new models get
>    cleaned frames, and one extra baseline measures the effect.
> 3. **The decisive test was too weak.** HyperKvasir has only 74 in-between UC images, too few to show that set
>    labels beat dropping them. Step 3 now also blurs the grades of 80% of LIMUC training patients to "0–1" or
>    "2–3", where the true grade is known, and compares set, drop and force on thousands of images.
> 4. **The image set for an endoscopist is ready:** 102 images, 10 of them shown twice.
>
> LIMUC itself contains ten images filed twice under neighbouring grades, a small real example of the ambiguity.

30 December 2026. This updates sections 7 and 8 of [report.md](report.md). The paper corrections and data problems listed there still apply.

## 1. Short answers

**What about the other small classes?** Most of them are not a problem. Small size is not the main cause of the errors; similar-looking neighbouring classes are. Only UC and esophagitis need special treatment for grading, and the two dyed classes need a different kind of solution.

**Should you leave classification?** No. Do not move to segmentation, report generation or visual question answering. Change what the classifier produces:

> From: one of 15 flat labels for every image.
> To: the clinical finding, its grade, and an honest "between these two grades, please check" when the image is ambiguous.

I call this **severity-aware classification with referral**. It uses your data and code, targets the errors that remain, and covers esophagitis and the dyed classes as well as UC.

## 2. Is the problem class size?

I tested this directly. Every class was cut to the same size (236 images; impacted-stool has only 131), then trained with 25%, 50% and 100% of the training part. This used frozen ResNet-50 features and duplicate-grouped cross-validation, so it is a screening test.

| Class | Original images | CGLE F1 | Equal size, 25% | Equal size, 100% |
|---|---|---|---|---|
| **esophagitis-a** | 403 | **0.713** | 0.501 | **0.515** |
| **ulcerative-colitis-mild** | 236 | **0.619** | 0.672 | 0.722 |
| **esophagitis-b-d** | 260 | **0.651** | 0.720 | 0.756 |
| z-line | 932 | 0.926 | 0.678 | 0.716 |
| ulcerative-colitis-severe | 615 | 0.877 | 0.697 | 0.746 |
| dyed-lifted-polyps | 1,002 | 0.930 | 0.773 | 0.825 |
| dyed-resection-margins | 989 | 0.930 | 0.785 | 0.833 |
| impacted-stool | 131 | 0.963 | 0.844 | 0.911 |
| retroflex-rectum | 391 | 0.963 | 0.939 | 0.961 |
| bbps-0-1 | 646 | 0.985 | 0.937 | 0.979 |
| bbps-2-3 | 1,148 | 0.991 | 0.887 | 0.935 |
| cecum, polyps, pylorus, retroflex-stomach | 764–1,028 | 0.985–1.000 | 0.938–0.983 | 0.955–0.989 |

- **Same size, very different results.** Retroflex-rectum (391 images) scores 0.963; esophagitis-a (403) scores 0.713.
- **With equal sizes, the weakest seven classes are exactly the UC, esophagitis/z-line and dyed classes.**
- **Four times more data barely helped esophagitis-a** (0.501 → 0.515). It helped UC-mild more (0.672 → 0.722).
- Class size still matters somewhat: across classes, CGLE's F1 correlates with size (Spearman 0.61). It correlates more strongly with this built-in difficulty (0.86).
- Impacted-stool's 0.963 is optimistic, because 83% of its images are near-duplicates. Its F1 fell by 0.142 when duplicates were kept together.

## 3. What to do for each class

| Classes | Real problem | Extra public data | Plan |
|---|---|---|---|
| UC mild, UC severe | Neighbouring grades | **Good.** LIMUC (11,276 images); TMC-UCM (7,978, described as public) | Train with LIMUC; test on an outside dataset |
| Z-line, esophagitis A, esophagitis B–D | Neighbouring grades, revised labels | **Weak.** GastroVision has 107 esophagitis and 330 z-line images; ERS has a few hundred ungraded esophagitis frames | Higher resolution, ordinal head, ungraded images as "A or B–D", referral |
| Dyed lifted polyps, dyed resection margins | The two scenes look alike and may overlap | **Weak.** GastroVision has 141 and 246 | Higher resolution and referral; ask a clinician to review errors |
| Impacted stool | Few distinct images | None found | Grouped evaluation; report honestly |
| Retroflex-rectum, BBPS 0–1 | None | Not needed | Nothing special |
| Removed classes: hemorrhoids (6), ileum (9), Barrett's (41 and 53) | Genuinely too few images | GastroVision has 95 Barrett's and 846 ileum images | Optional: test whether the model refers these unfamiliar images. Do not claim to classify them |

**No public dataset I found has full esophagitis grades A, B, C and D.** A 2026 study used [4,263 graded images](https://academic.oup.com/gastro/article/doi/10.1093/gastro/goag046/8691711), but I found no statement that they are available. You could ask the authors. Ungraded esophagitis images can help separate "normal" from "esophagitis"; they cannot teach A versus B–D.

**HyperKvasir also has 99,417 unlabelled images.** They could support self-training for esophagitis. I rank this as optional: my search found no 2023–2025 study showing a classification gain from them, and automatic labels may repeat the same boundary mistakes.

## 4. Should the task change? Options compared

| Option | Recent evidence | Fit for you | Decision |
|---|---|---|---|
| **Severity-aware classification with referral** | GI referral shown for a yes/no task; none found for graded GI classes | Targets nearly all remaining errors; needs modest GPU | **Recommended** |
| New attention or fusion model | [MultiAttenGastro (2026)](https://arxiv.org/abs/2609.05070): no decisive gain over eight backbones | Same novelty objection as before | No |
| Class balancing | [FoPro-KD (2023)](https://arxiv.org/abs/2305.17421): rare-class accuracy about 32% against 27%, with overlapping spread | Size is not your main problem; balancing gave me no detectable macro-F1 gain | Use as a baseline only |
| Synthetic images | Gains on rare lesions ([EndoRare, 2025](https://arxiv.org/abs/2512.24278)) and polyps ([PathoPolyp-Diff, 2025](https://arxiv.org/abs/2502.05444)) | A generator trained on uncertain grades would copy the uncertainty | No |
| Segmentation | Active field | Your hard classes have no masks; needs clinicians | No |
| Visual question answering, reports | [EndoBench (2025)](https://arxiv.org/abs/2505.23601): best model 49.5%, physicians 74.1%. [GI-Bench (2026)](https://arxiv.org/abs/2601.08183): models still hallucinate findings | Crowded, GPU-heavy, does not use your strengths | No |
| Foundation model | [EndoDINO](https://arxiv.org/abs/2501.05488), [RATNet](https://arxiv.org/abs/2604.05649) | You cannot match their scale, but can use public weights | Use as a backbone only |
| Unknown-class detection | [NCDD (2024)](https://arxiv.org/abs/2412.01590), [NERO (2025)](https://arxiv.org/abs/2506.15404) | Useful for removed classes | Optional extra |

**Why referral looks promising.** I tested it on your saved predictions, without training:

| Model | Error, all images | Error after referring the least certain 10% | Error after referring 20% |
|---|---|---|---|
| ResNet50 | 7.28% | 2.73% | 1.18% |
| Balanced-MixUp | 6.71% | 2.94% | 2.13% |
| CGLE | 6.14% | 2.94% | 2.25% |
| ResNet50 + CGLE averaged | 5.39% | 2.21% | 1.18% |

- 81–87% of the least certain images belong to the UC, esophagitis/z-line and dyed families. The model is unsure in the right places.
- In 49 of CGLE's 65 errors, the correct class is its second choice.
- CGLE does **not** beat ResNet50 once uncertain images are referred.
- This is one test split that contains duplicates, so expect smaller gains under clean evaluation. Referral itself is a known method, not a contribution.

## 5. What the closest papers leave open

| Paper | What it does | What remains open |
|---|---|---|
| [RATNet (2026)](https://arxiv.org/abs/2604.05649) | One encoder for five datasets including LIMUC and HyperKvasir, **without unifying labels**. No ordinal loss described in what I read | One shared severity scale across datasets; in-between grades |
| [EndoExtend24 (2024)](https://arxiv.org/abs/2410.21302) | Pretrains on ten merged datasets with class mappings for different label detail | Severity scales; uncertain labels as sets; clean grading tests |
| [Mayo scoring across cohorts (2026)](https://academic.oup.com/ecco-jcc/article/20/8/jjag122/8763903) | Trains on LIMUC, tests on two outside cohorts; agreement (QWK) 0.81–0.85 | One disease only; no mixed training; no referral reported |
| [Uncertainty across endoscopy (2026)](https://doi.org/10.3390/biomedicines14071616) | Referral on HyperKvasir, normal or abnormal only | Referral for grades |
| [OCP-PLL (2026)](https://doi.org/10.1016/j.media.2026.104399) | Set labels, grade order and grade ranges on nine medical grading datasets. **Read in full; see below** | One model for several scales plus ordinary findings; combining datasets with different label detail; referral |
| [CDW-CE](https://arxiv.org/abs/2412.01246), [CLoE](https://arxiv.org/abs/2508.13280) | Better losses and training order for Mayo grading | One scale only |

**The claim to aim for:**

> One endoscopy model that recognises findings and grades severity on several clinical scales, by combining datasets that label the same scale in different detail (exact, in-between or ungraded), and refers an image when the evidence is unclear.

**What OCP-PLL already covers, so we must cite it and not claim it**

- Training a medical grading model on a set of allowed grades while using their order.
- Contiguous grade ranges with a coverage guarantee.
- Real disagreement between readers as the source of a label set (one acne dataset).
- Checking whether a grade range crosses the referral threshold, for diabetic retinopathy.

**What it leaves open**

| | OCP-PLL | Our plan |
|---|---|---|
| Training | One model per dataset, one scale each | One model, UC and esophagus scales plus ordinary findings |
| Where label sets come from | Simulated from a model's confusions in 7 of 9 datasets; reader grades in 2 | The datasets' own coarser labels (Mayo 0–1, "esophagitis") |
| Combining datasets | No | Yes; this is the decisive test |
| Uncertain image | Always gives a range | Range or referral, with error measured at fixed referral rates |
| Outside test | None; named as future work | Unseen LIMUC patients and GastroVision |
| Endoscopy | None | Yes |

**Consequences**

1. **Combining datasets with different label detail is now the main claim.** Set labels and grade ranges are tools.
2. **OCP-PLL is a required comparison, now coded** (three runs per fold in step 3; see [severity/README.md](severity/README.md)). The paper cannot claim a better loss: for our two-grade label sets, its POP-Ord loss and ours have the same gradient up to delayed updates. What can be shown is that one model over several datasets and scales matches or beats separate models.
3. **Ranges may be too wide to help.** Its ranges average about 2.6 grades, and about 65% cross the referral threshold in diabetic retinopathy. Mayo has only four grades, so width matters as much as coverage.
4. **Expect small gains.** Its average improvement is 1.27 points of macro-accuracy.

I found no paper doing all of this. **The individual parts are known.** The paper must show that combining them beats the simple alternatives. OCP-PLL and RATNet are the two biggest threats to novelty. The OCP-PLL supplement, which compares other ordinal range methods, has not been read.

## 6. Proposed model

1. **Backbone:** a standard strong network at 448 px or higher, with correct aspect ratio, normalisation and augmentation.
2. **Finding head:** nine groups (UC, esophagus junction, dyed, bowel cleanliness, cecum, polyps, pylorus, two retroflex views).
3. **Grade heads:** UC (Mayo 0–3) and esophagus junction (z-line, A, B–D). Ordinary heads for the dyed and cleanliness groups.
4. **One loss for all label types:** the model is rewarded for probability placed on any grade the label allows.

| Label in the dataset | Allowed answers |
|---|---|
| LIMUC Mayo 2 | 2 |
| HyperKvasir UC 1–2 | 1 or 2 |
| ERS "active" UC | 1, 2 or 3 (a clinician should confirm) |
| GastroVision "Esophagitis" | A or B–D |

5. **Output:** one answer when confident, two neighbouring grades when unsure, referral otherwise. Thresholds are set on validation data only.
6. **Your local/global idea:** test high-resolution regional attention against simple concatenation. Keep it only if it wins.

## 7. Experiments, in order

| Step | Work | GPU | Continue if |
|---|---|---|---|
| 1. Preparation | Duplicate-grouped 5-fold splits; one shared recipe; data loaders; loss; tests; read OCP-PLL in full | None | Novelty claim survives OCP-PLL |
| 2. Strong baselines | ResNet50 and one modern backbone at 224 and 448 px; CGLE and concatenation retrained identically | Yes | Always useful |
| 3. **Decisive test** | Add LIMUC with the set loss. Compare against (a) HyperKvasir only, (b) dropping uncertain labels, (c) forcing them into one class, (d) a separate head per dataset, as in RATNet, (e) OCP-PLL | Yes | Set labels beat (a)–(d) and OCP-PLL on HyperKvasir alone, with CIs that exclude 0; at most 0.02 QWK worse than a UC-only OCP-PLL model on the same images |
| 4. Esophagitis | Ordinal head; add ungraded esophagitis and extra z-line images | Yes | Agreement on the A/B–D scale improves and z-line is not harmed |
| 5. Referral | Error at 5%, 10% and 20% referral; grade ranges; compare with plain confidence and with averaging several models | Little | Beats plain confidence |
| 6. Attention | Regional attention against concatenation | Yes | It wins; otherwise drop it |
| 7. Outside tests | TMC-UCM or held-out LIMUC patients for UC; unused GastroVision images for shared classes | Little | Report whatever is found |

**Rules that protect the result**

- Fix the main measure before training: grading agreement (QWK) for UC and for esophagus, with macro-F1 second.
- GastroVision cannot be both training and test data. Reserve its test images before step 4.
- Do not use Kvasir-v2 (86% overlaps HyperKvasir). The 2026 [Endo-UC dataset](https://arxiv.org/abs/2603.14559) contains all 851 HyperKvasir UC images; remove them before any use.
- Check public backbone weights for prior training on HyperKvasir or LIMUC. RATNet and EndoExtend24 used both.
- Use the same folds, recipe and tuning effort for every model, and several seeds for the final ones.

## 8. My confidence

| Outcome | Chance (my judgement) |
|---|---|
| Fixed pipeline beats CGLE under the same clean protocol | 85–90% |
| LIMUC improves UC grading over HyperKvasir alone | 65–70% |
| Set labels beat a separate head per dataset (needed for novelty) | 35–40% |
| Clear improvement in esophagitis A versus B–D | 30–35% |
| Referral gives a useful error reduction under clean evaluation | 80–85% |
| Referral method beats plain confidence | ~40% |
| Enough for the full method paper | ~35% (was 40% before reading OCP-PLL) |
| At least the evaluation paper is publishable | ~70% |

**The weakest point is esophagitis**: little public data, ambiguous labels and no outside grading test. The paper must state this openly.

**If step 3 fails,** write the evaluation paper: what limits HyperKvasir classification. Lead with class difficulty not being explained by size, revised labels, duplicates, and referral. Steps 1, 2 and 5 are reused in full.

## 9. What is still needed

1. **An endoscopist** for the prepared image set; two if possible, so that their agreement can be measured. It would show whether the errors are model mistakes or real ambiguity. A non-clinician cannot replace this. Without a reviewer the experiments can still run, but the paper must state the limit and cannot say which label is right.
2. **The GPU** and how many hours it is available.
3. **The reviewers' comments** on the rejected paper.
4. Optional: TMC-UCM, reportedly on Baidu Drive. I have not confirmed its licence.

## 10. Reliability of this review

- **Measured on your files today:** sections 2 and 4 (referral table). Resolution and balancing results are from [report.md](report.md).
- **Read in full or part:** RATNet, EndoExtend24, EndoDINO, FoPro-KD, the 2026 Mayo cohort study, the 2026 uncertainty study, EndoRare, PathoPolyp-Diff, EndoBench, the 4,263-image esophagitis study, ERS, Endo-UC, MultiAttenGastro, CDW-CE, CLoE. OCP-PLL in full, without its supplement.
- **Abstract or search summary only:** GI-Bench, NCDD, NERO, and the TMC-UCM paper. The 2026 cohort study also describes TMC-UCM as public.
- **Could not be opened:** a [2026 esophagitis grading study](https://doi.org/10.1177/20552076261458065) that uses HyperKvasir, HierTAC-Net, and DivGI's full text. DivGI reportedly learns hierarchical labels, so **predicting the group first is not new by itself**. Read all three before writing.
- "I found none" means none in these searches, not proof that none exists.

This file is committed only on the local branch `severity-referral`. Remove or edit it before pushing if the branch should be public. The report stays uncommitted.
