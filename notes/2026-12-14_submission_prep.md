# 2026-12-14 - Submission prep: TMLR quota, ICLR 2027 workshops, change list, reread checklist

## TMLR quota (checked 2026-12-14 against jmlr.org/tmlr/editorial-policies.html)

- Rule: Generalized Harmonic Quota Rule, N_1 = 2, N_9 = 9 (doubled for reviewers/AEs). Every author starts
  "each year" with budget 2. A sole-author submission costs exactly 1. Desk rejects still spend budget.
- 2026: #13801 (ElasticMLA, desk-rejected 2026-11-08) + #14352 (OOD label-free score, desk-rejected
  2026-11-21) = 2.0 spent. No further sole-author submission possible in 2026.
- January 2027: the policy text says the budget is per year; under a calendar-year reading it resets to 2
  on 1/1. The quota paper (arXiv 2606.10293) allows calendar or rolling windows and does not say which
  TMLR uses. Under a rolling 12-month window, January would NOT be possible (both 2026 submissions are
  from November). **Action (author, after 1/1): the OpenReview submission form refuses an over-quota
  submission; if it refuses, ask tmlr@jmlr.org which window applies.**
- Resubmission rule: "entered as a new submission and a link provided to the previously rejected
  submission as well as a description of the changes made since." Only the AE sees the link.
- Length: no hard cap; main body > 12 pages gets the 4-week review clock. Current build: Conclusion on
  p.12 of 20 (rebuilt 2026-12-14, 0 identity strings).
- Workshop overlap: allowed only if the workshop is "publicly declared, in writing, to be non-archival".

## ICLR 2027 workshops (checked 2026-12-14)

- Workshops 29-30 April 2027; suggested paper deadline 1 Feb 2027; organizers must notify by 26 Feb.
- Acceptance notification to organizers was 7 Dec 2026, but iclr.cc/virtual/2027/events/workshop still
  lists 0 workshops. Only lead so far: an "Efficient Reasoning" workshop whose CFP mentioned KV-cache
  compression and quantization (its page now 404s). Recheck around 2026-12-21.
- Selection criteria: explicitly non-archival in writing; accepts papers under review at a journal;
  topic fit (efficient inference / KV cache / evaluation methodology); page limit (likely 4-9 pages, a
  cut-down of Sections 3 and 5).

## Change list for the resubmission form (supersedes the 2026-11-15 draft, whose item 2 is outdated)

This is a resubmission of #13801 (desk-rejected 2026-11-08 for clarity of writing). Changes:
1. Reframed as a measurement paper ("Mean-Safe Is Not Tail-Safe"). The main claim is the gap between
   the mean-safe and worst-offset-safe latent rate of a token; the learned router is a one-page case study.
2. Pre-registered controls for the gap, each reported whatever its sign: budget sensitivity (ratio >= 6.5
   for epsilon 0.05-0.5 nat), rate grid extended to zero (ratio 15-20), KL divergence and greedy flips
   (gap holds at 0.05-0.1 nat, falls below our criterion at 0.01), quantization bit width as the rate
   axis (inconclusive by our thresholds), order-statistic and equal-norm perturbation nulls, and
   replication of the spectrum and nulls on DeepSeek-V2-Lite.
3. Post-hoc analyses labeled as such: horizon dependence (the ratio grows with H; the worst-offset rate
   stays above half the latent from 4 to 128 offsets), shared-draw nulls, per-probe agreement.
4. Joint application with rate-matched controls: mean-safe rates pass a mean-loss check while 29% of
   positions exceed the budget, as many as uniform truncation at equal bytes.
5. Measured int8/int4 latent quantization baseline: int8 dominates the packed cache on bytes; stated
   plainly in the abstract.
6. Positioning against recent work on per-request and per-token KV risk and on MLA latent quantization.
7. Prose rewritten for clarity, terms defined before use; status/process history removed; latency,
   router training and additional controls moved to appendices. Main text fits 12 pages.

## Reread checklist for the author (TMLR: authors own every sentence)

Read `manuscript/latex_tmlr/main.pdf` (built from `manuscript/draft.md`), in this order, since these
changed most in the November review rounds (`git diff 860188c HEAD -- manuscript/draft.md`):
1. Abstract and Section 1 contribution bullets: every number must be one you can defend from Tables 2-6.
2. Section 5.2 (pp. ~6-9): budget, horizon, KL, bit width, order statistics, equal-norm. The densest text.
3. Section 5.4 and Table 6: the joint test and its rate-matched controls.
4. Section 6 (case study) and Section 8 (Conclusion).
Edits go into `manuscript/draft.md` only; then rerun the converter and tectonic and recheck that the
Conclusion stays on p.12.

## Review rounds 4-5 (2026-12-14, after the author's full reread)

- Round 4 (fresh reviewer subagent): 18 findings, 4 must-fix: Conclusion spilled ~6 lines onto p.13;
  "gains and losses cancel" contradicted the harm-only criterion (0.103 vs 0.071 signed vs 0.718 max:
  cancellation explains little; harm falls at ~4 of 32 offsets and averaging dilutes it); abstract too dense
  (17 sentences, ~20 numbers -> 10 / ~9); post hoc structure claims unlabeled and against R3's
  pre-registered reading (pre-registered sign null 0.758 vs 0.718 now reported first).
- Improver subagent applied them; corrected two reviewer errors ("no fewer than uniform" -> "about as
  many": 28.6% vs 29.3%; rotation "about half" -> "about 50 points"). 93-96% -> 93-97% (DSV2-Lite 96.6%).
  Fig 1(b) panel retitled "Harm at a few offsets, diluted by the mean".
- Round 5: 15/18 resolved, no must-fix, "would not desk-reject". Five should-fixes applied, incl. the
  whole-cache int8 byte fraction 0.56 (30M) / 0.53 (250M) of fp16 MLA, computed as
  (d_c + 2 + 2 d_R) / (2 (d_c + d_R)). Cuts for space: equal-norm exceedance shares and kurtosis 11.3.
- Final: Conclusion ends p.12, 20 pages, 0 identity strings, 138 tests OK.

## Review cycle 0 (2026-12-14, three-reviewer panel: KV expert, methods, AE)

- Panel: acceptance about 40-50% as is, 65-80% with fixes (reports in notes/review_cycles/).
- Applied (text only): thesis paragraph and abstract takeaway; lead with the worst-offset level and the
  joint result, the ratio stated as H/epsilon/floor-dependent; epsilon reachability (int8 0%, int4 ~5.5%);
  Section 6 halved (storage formula, controls, p-values to Appendix B) with the mean-loss endpoint
  disclosed; scope (H <= 128, contexts 256-512, teacher forcing); pre-registration honesty in 4.2 (plans
  committed 1 min / 49 s / 11 min before offline analyses of already-examined records) and R2 k=H
  statement restored; shared-draw Gaussian 0.097 [0.086, 0.109] restored; in-sample oracle caveat for
  the joint test; flip claims reworded; layer-0 caveat; BellowsKV, KV-COBRA, SlimKV cited; Fig 1(b) labels.
- Rejected: mu + 2.5 sigma predictor, 5.2 verdict table, single-token figure, Broader Impact section.
- Needs experiment -> R11 (pre-registered 8a4b1d4): per-position exceedance at matched bytes.
- Checks: Conclusion on p.12 (21 pages total), 0 identity strings, 138 tests OK.

## R11 results folded in (2026-12-14)

- R11 (pre-registered 8a4b1d4; 30M local, 250M Kaggle perpos250; all sanity checks passed): share of
  positions above 0.10 nat at the router's bytes. fp16 0, int8 0, int4 5.5-5.6%; coordinate-basis
  allocations 36.5-45.2% (router lowest, ties lookup at 250M); uniform principal-direction 0.8-2.0%.
  Readings: (a) not triggered; (c) int8 dominance extends to the per-position metric everywhere.
- New Table 9 in Section 6; abstract, contributions, Limitations and Conclusion updated; Section 5.2
  prose trimmed for space (numbers kept in tables). Conclusion on p.12; 151 tests OK.
