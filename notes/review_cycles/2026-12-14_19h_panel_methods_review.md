# TMLR Review — Reviewer 2 (methodology and statistics)

Submission: "Mean-Safe Is Not Tail-Safe: Token-Wise Latent Capacity in Multi-Head Latent Attention"
(reviewed from `manuscript/draft.md`; code under `experiments/`, `code/elastic_mla/`; analysis plan in
`notes/2026-11-14_tmlr_resubmission_plan.md`).

## Summary

The paper defines, for each cached token in an MLA model, a "safe rate": the smallest saliency-ordered
latent prefix such that the upper-tail mean (top-k of H=32 per-offset next-token loss changes) stays
below epsilon=0.1 nat, using a suffix rule on a discrete rate grid. It contrasts the mean criterion
(k=H) with the worst-offset criterion (k=1). On three TinyStories MLA models (30M-250M) and on
DeepSeek-V2-Lite, the worst-offset rate is 72-79% of d_c while the mean-safe rate sits at or near the
grid floor (on an extended grid, ~80% of tokens are mean-safe at rate 0). Controls are a budget sweep,
a horizon sweep (post hoc), KL and greedy-flip metrics, equal-norm perturbation nulls, order-statistic
nulls, a joint (32-of-384 positions) application at 250M with byte-matched references, a basis
ablation, and a GPT-2 per-head KV replication. A pre-registered learned router with a byte-exact
packed cache is a secondary case study; it ties a per-token lookup table and is dominated by int8.

The paper is unusually candid: it labels pre-registered / exploratory / post hoc analyses, reports
negative and inconclusive outcomes, and states that the order-statistic nulls reproduce most of the
worst-offset rate. My concerns are about (i) what the headline ratio measures given that it is largely
fixed by design choices, (ii) whether the controls address the "mechanical artifact" objection in the
sense the text implies, (iii) an in-sample confound in the joint test, and (iv) how much weight the
word "pre-registered" can carry here.

I reproduced several numbers from the stored 250M records
(`kaggle_output/review_reruns/spectrum250/spectrum250_v5/risk_capacity_v5_records.json`):
worst-offset rate 0.718, 0.700 with j=0 excluded, 0.693 under first crossing, and 96.1% of probes with an
offset above epsilon at the mean-safe rate. All match the draft.

## Strengths

1. **Clean intervention.** The probe changes one token's latent prefix in all layers and leaves every
   other position at full width. The deltas are deterministic, with no sampling noise, and full-rank
   KL is below 6e-7. A unit test shows that the full-attention probe equals incremental cached
   decoding with the latent masked.
2. **Provenance discipline.** Every script hashes its inputs and stops on a mismatch. The stop rules
   for reproducing earlier runs are real: one DeepSeek rerun was downgraded to exploratory because it
   reproduced only 93% of probes.
3. **Honest reporting.** The draft keeps results that cut against it: KL at 0.01 nat falls below the
   criterion, the bit-width axis is inconclusive, the mean-safe joint allocation is no better than
   uniform, and the basis effect does not transfer to DeepSeek-V2-Lite. Floor censoring is stated
   (mean-safe rates are upper bounds and ratios lower bounds), and the low-rank grid extension was run
   to address it.
4. **Exact-byte comparisons.** The packed-cache byte formula makes the router controls byte-identical
   by construction. The earlier, non-matched heuristic tally is withdrawn explicitly.
5. **The right inference unit.** Sequence-cluster bootstrap is used throughout, with paired
   differences where probes are shared.

## Weaknesses

**W1 (major). The headline ratio ("15-20x") is mostly set by design choices, so it is a weak summary.**
The mean criterion with epsilon over H offsets is a budget on the summed change of H·epsilon = 3.2 nat.
The worst-offset criterion is a budget of 0.1 nat on each position. Using the same epsilon for both
makes the ratio a function of H by construction. The paper's own numbers bear this out:

- the ratio runs from 2.3 at H'=4 to 23 at H=128;
- under KL it runs from 2.4 to 5.8 across budgets;
- it is censored at the grid floor (the per-probe ratio quantiles saturate at 512/16=32: q75=28, q90=30);
- on the extended grid it is driven by the ~20% of probes whose mean-safe rate is not zero.

The abstract picks the most favourable cell (loss, epsilon=0.1, H=32, extended grid). Two quantities
are robust and informative: the level of the worst-offset requirement, which is stable across H at
0.55-0.74, is present in GPT-2 and is basis-sensitive; and the fact that per-offset changes are
dispersed around a near-zero mean.

My own check on the stored 250M records: the row mean mu(r) is 0.049 nat at r=16 against a row s.d.
sigma(r) of 0.29, and 0.002 against 0.050 at r=384. A two-parameter rule, mu(r)+2.5·sigma(r) <=
epsilon with the suffix rule, predicts a mean r*_1 of 0.699 against the observed 0.718, with
per-probe r=0.78.

*Fix (text plus a cheap analysis on stored data):*
- Lead with the worst-offset level and the fraction of positions over budget.
- Report the ratio with its H, budget and metric range in the abstract, or drop it there.
- Add a mu(r)/sigma(r) figure from the stored records. It shows directly what the gap consists of:
  truncation mostly redistributes loss across future positions.

**W2 (major). The nulls do not rule out the "mechanical artifact" objection, and Section 5.2 is framed
as if they partly do.**

- The Remark correctly concedes monotonicity in k.
- The order-statistic nulls keep each row's mean and s.d. (Gaussian), or its absolute deviations
  (sign-randomized). With the row's dispersion held fixed, reproducing the maximum is close to
  guaranteed. With 32 offsets and random signs, some large deviation almost always lands positive.
  So "the spectrum is nearly reproduced from the magnitudes alone" is close to a tautology. It cannot
  separate "the gap is a substantive property of truncation" from "the gap is max-versus-mean of any
  dispersed vector". What carries the empirical content is the size of the dispersion at each rate,
  and the nulls hold that fixed.
- The real answer to "per-token CE moves by more than 0.1 nat under any small perturbation" is in the
  paper but not presented as such:
  - per-token int8 leaves no position above epsilon, so the measurement is not saturated by numerical
    jitter;
  - on the bit-width axis about 3 bits suffice at the worst offset;
  - isotropic equal-norm noise needs 0.18-0.28 less rate than truncation.

*Fix (text):*
- State plainly that the order-statistic nulls test whether the rows' tails are unusual given their
  dispersion, not whether the gap is mechanical.
- Move the int8 / bit-width / isotropic evidence to the front of 5.2 as the answer to the
  perturbation-size objection.
- Bring the inconclusive bit-width result into the abstract's robustness list. The abstract
  currently lists only the axes on which the gap holds.

**W3 (major). The shared-draw sensitivity result is reported selectively.**
The post hoc shared-draw variant moves the Gaussian null to observed minus null = 0.097 [0.086, 0.109]
at k=1 (`experiments/review_descriptives.json`, `order_statistic_shared_draw.gaussian.1`). Its
interval straddles the pre-registered 0.10 threshold. The draft reports the null's level (0.621) and
the sign-randomized agreement, but not this difference
(`manuscript/draft.md:381-383`), and then says "Neither description changes the pre-registered
reading." Under the shared-draw sensitivity, the pre-registered Gaussian reading is borderline.

*Fix (text):* report 0.097 [0.086, 0.109] next to 0.621, and say that the Gaussian reading is
sensitive to the per-rate redraw.

**W4 (major). The joint test (Table 6) compares an in-sample oracle with references that do not see
the data, and its 2-epsilon composition threshold is not derived.**

1. The "own" allocations use r* computed from the isolated deltas of the same 24 sequences and the
   same future tokens they are then scored on. Uniform and shuffled placement have no such hindsight.
   So "the worst-offset criterion places rate usefully" (4.4% against 9.7% of positions) is partly
   in-sample selection, and is not evidence about a deployable criterion.
2. The pre-registered "sequence mean <= 2·epsilon" rule has no derivation. With 32 probes per 384
   positions and H=32, each position lies in about 2.7 probes' horizons. Under additivity the expected
   sequence-mean change is set by probe density times the realized per-probe means (mostly far below
   epsilon), not by epsilon. "+0.102 sits at the per-token budget" is therefore a coincidence of
   density, not evidence that "mean safety carries over to the quantity it controls".

*Fix:*
- Label the "own" rows as in-sample oracle allocations.
- Drop or rephrase the "carries over" sentence.
- Cheap analysis: compute the additive prediction from the stored isolated deltas, at the assigned
  grid rates, at every position, and compare it with the joint deltas. Rerunning the six allocations
  costs 24×6 forwards at 250M, which fits on a laptop GPU. This is the composition test the section
  wants.

**W5 (major). How much "pre-registered" can certify is overstated.**
The plan is a note in an author-controlled repository, and commit timestamps can be set by the author.
Several analyses were offline recomputations on records the authors had already examined:

- R1, plan commit `3427fa0` at 23:52:25 and result `c9be319` at 23:53:34;
- R3, plan `2a3401a` at 02:24:01 and result `c634808` at 02:24:50;
- R10b, plan at 18:02, results committed at 18:13.

Nothing suggests misconduct. But these timestamps cannot show that results were unseen, and the
records had been examined in earlier drafts. In addition:

- "pre-registered" appears about 25 times, including in the abstract;
- the "independent audit script" was written by the same authors;
- one pre-registered reading was not followed. R2's rule says that if the null is within 0.10 at k=H,
  "the paper must state that the spectrum reflects loss sensitivity to perturbations of that norm, not
  the information in the dropped channels". The draft instead calls the k=H comparison "not
  informative" (`draft.md:394-396`). That may be the better judgment, but it is a deviation and should
  be listed with the router's two documented departures.

*Fix (text):*
- Use "analysis plan committed before computing" for the offline analyses.
- State that the underlying records had been examined before the plan was written.
- List the R2 k=H deviation in Section 4.2 / Appendix B.
- Replace "independent audit" with "separate audit script".

**W6 (minor-major). "The gap holds in greedy flips" is not what was measured.**
No flip-based spectrum was computed. What was reported is the flip rate at the loss-derived rates. At
the worst-offset-safe rate, 19-25% of probes still flip, so worst-offset loss safety does not give
flip safety. The raw flip arrays at every rate are stored
(`experiments/metric_bitwidth/*.raw.npz`), so a flip-based r* is cheap to compute: "no flip at any
offset" against "mean flip rate <= tau".

*Fix:* compute it, or reword the abstract to "greedy flips at the loss-derived rates show the same
pattern".

**W7 (minor-major). The probe's validity for real compression is asserted rather than tested.**

- Rates are measured with one token truncated and all others at full width, under teacher forcing.
  The motivation, that a changed prediction redirects decoding, is never tested at generation level.
- The only multi-token test truncates 8% of positions.
- The quantity that matters in practice is the share of positions over budget when all tokens are
  compressed. The int4 result already shows it (mean +0.0018 nat, 5.5% of positions above epsilon),
  and it is the cleanest illustration of the paper's thesis.
- The router runs compress every token, but report no position-level tail.

*Fix:*
- Report the int4 point as an all-token example of "mean-safe is not tail-safe".
- If per-position losses of the router fresh-window runs can be regenerated cheaply at 30M, report
  positions above epsilon for the router and its exact-byte controls.
- State the teacher-forcing limitation explicitly in Section 7.

**W8 (minor). "93-97% of tokens exceed epsilon at their mean-safe rate" is mostly a statement about
the grid floor.**
At 250M, 81% of mean-safe rates sit at r=16, so the statistic largely measures harm from near-total
truncation. Whether the fragility is spread or concentrated is better shown by the distribution of
r*_1. For example, at 250M only 2.9% of r*_1 are at the floor and 77/768 need the full latent.

*Fix:* add an r*_1 histogram or quantiles, and qualify the 93-97% statement.

**W9 (minor). Interval methods and cross-model statements.**

- Percentile cluster bootstrap with 24 clusters tends to undercover. Where a decision sits near a
  threshold, give a bias-corrected (BCa) or t-based interval, or a permutation test:
  - joint worst-offset own minus uniform, -5.4 [-6.3, -4.4] against the 5-point rule;
  - covariance-null differences;
  - shared-draw 0.097.
- "The premium is about 0.65 in all three models, the intervals overlap" (`draft.md:272`) reads as
  evidence of equality. Overlapping intervals are not an equivalence test, and there is one training
  seed per model.
- The DeepSeek "intervals do not overlap" comparison mixes text distribution, grid fraction and model.
- Table 2 and Table 7 omit intervals for the trained models. Please add them.

**W10 (minor). Reproducibility gaps.**

- The 30M and 122M spectra survive only as aggregates. 122M has none of the controls, yet "three
  models" appears in the abstract.
- The checkpoints are not in the supplement. Please state where the anonymized checkpoints will be
  released.
- The j=0 exclusion (0.700) has no committed script or artifact. I reproduced it from the records.
- The DeepSeek saliency calibration is not deterministic in fp16. Report this as test-retest
  reliability: r* agrees on 99.7% of probes at k=H and 93.0% at k=1, and the k=1 mean is 0.784
  against 0.787.
- Quantization JSONs had derived fields hand-corrected on 2026-12-14
  (`experiments/latent_quantization/quant_*.json`, `latent_bytes_fraction_correction`). Prefer
  regenerating them with the script so that the hash chain covers the corrected values.

**W11 (minor). The scope of "bounds the deployed cache" (`draft.md:514-515`).**
The probe truncates layer 0 as well (`experiments/analyze_risk_capacity_spectrum.py:233-249`, all
layers masked). The packed cache and router always keep layer 0 at full width (Section 6). The
coordinate spectrum is therefore not literally the requirement of the deployed cache. Please reword,
or note the difference.

## Code-versus-paper checks

| Item | Location | Finding |
|---|---|---|
| Suffix rule, top-k mean, probe window [t, t+H) | `analyze_risk_capacity_spectrum.py:98-135, 153-165, 520-541` | Matches Sections 3.2-3.3. |
| Sequence-cluster percentile bootstrap | same file, `:167-192` | As described; 2000 draws in the main run, 10000 in later scripts. |
| Order-statistic nulls | `analyze_order_statistic_null.py:48-55` | Fresh draw per (probe, rate) row, as disclosed. Shared-draw variant in `analyze_review_descriptives.py:169-193`. |
| **Discrepancy (W3)** | `draft.md:381-383` against `review_descriptives.json` | Shared-draw Gaussian difference 0.097 [0.086, 0.109] at k=1 is computed but not reported. |
| **Deviation (W5)** | plan R2 reading against `draft.md:394-396` | The prescribed k=H statement is replaced by "not informative" without being listed as a deviation. |
| Joint test | `analyze_low_rank_and_matched_joint.py:194-201, 211-212` | Positions from the first probe on, one value per sequence, unweighted bootstrap. "Own" rates are the in-sample r* (W4). |
| **Scope (W11)** | `analyze_risk_capacity_spectrum.py:233-249` | All layers truncated, including layer 0. The deployed cache keeps layer 0 full. |
| Row-shape descriptive (3.3 against 2.1 s.d.) | `analyze_review_descriptives.py:187-192` | Pools all rates. I checked it at the binding rows only: 3.27, kurtosis 10.7, so the claim stands. |
| j=0 exclusion 0.700, first crossing 0.693 | no committed artifact for 0.700 | Reproduced by me from the records. |

## Requested changes

**Critical to acceptance** (all textual, or cheap on stored data):

1. W1: reframe the headline around the worst-offset level and the share of positions over budget.
   Give the ratio's range across H, budget and metric wherever the ratio is quoted. Add the
   mu(r)/sigma(r) decomposition from the stored records.
2. W2: state what the order-statistic nulls can and cannot show. Put int8, bit-width and isotropic
   noise forward as the answer to the perturbation-size objection, and add the inconclusive
   bit-width axis to the abstract.
3. W3: report the shared-draw Gaussian difference and its interval.
4. W4: label the "own" joint allocations as in-sample oracles, and remove or justify the "mean safety
   carries over" sentence and the 2-epsilon rule.
5. W5: qualify "pre-registered" for the offline analyses on already-examined records. List the R2 k=H
   deviation, and drop "independent" from the audit description.
6. W6: either compute the flip-based spectrum from the stored arrays, or reword the flip claim.

**Would strengthen:**

7. W4: additive-versus-joint composition test per position (24×6 forwards at 250M).
8. W7: a small generation-level check at 30M (divergence of greedy continuations after truncating
   one token at the mean-safe and the worst-offset-safe rate). Also the position-level tail of the
   all-token router and int4 runs.
9. W8: r*_1 histograms. W9: bias-corrected (BCa) or permutation intervals near thresholds, intervals
   in Tables 2 and 7, and no equality language for the premium.
10. A second training seed at 30M (cheap, local MPS). This would give the first estimate of
    between-run variance for the premium and the worst-offset level.
11. W10: release the checkpoints and an artifact for the j=0 figure. Report the DeepSeek rerun as
    test-retest reliability.
12. A second seed of the covariance-shaped null at 30M (local). The per-probe correlation of 0.44-0.48
    with truncation needs a noise ceiling (null against null) before "which directions are perturbed
    matters for each token" (`draft.md:403-406`) can be claimed. If two draws of the same null
    correlate about as weakly, the per-token mismatch is draw noise, not direction specificity.

## Recommendation

**Leaning accept, conditional on the critical changes.** On TMLR's criteria:

- Criterion 2 (interest to some of TMLR's audience) is clearly met.
- Criterion 1 (claims supported by accurate, convincing and clear evidence) is mostly met for the
  narrow claims: the worst-offset requirement is high, stable across horizons and models, not an
  artifact of numerical jitter, and not captured by mean loss.
- The framing still leans on a ratio largely fixed by design, on null controls that cannot answer the
  objection they are placed against, and on an in-sample joint comparison.

None of the fixes needs new training.

**Confidence:** 4/5. I checked the core probe, the null and joint scripts, and reproduced the key
250M numbers from the stored records.

**Acceptance probability as is:** about 40%. With the critical changes, about 70%.
