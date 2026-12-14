# TMLR Reviewer 3 / Action Editor view — "Mean-Safe Is Not Tail-Safe"

Reviewed: manuscript/draft.md at 0d81ae7 and manuscript/latex_tmlr/main.pdf (20 pp, main text ends p.12).
Perspective: generalist ML researcher outside KV-cache compression; then AE deciding the outcome.

## Summary

The paper asks how many MLA latent channels a single cached token must keep. It defines a token's
"safe rate" under two criteria over the next H=32 predictions: the mean loss change stays under
eps=0.1 nat (mean-safe), or every one of the 32 changes does (worst-offset-safe). On three small
TinyStories MLA models and DeepSeek-V2-Lite, mean safety needs ~4-9% of the latent (often zero),
worst-offset safety 72-79%. A long list of controls (budget, horizon, KL, greedy flips, order-statistic
and equal-norm nulls, GPT-2 per-head KV, rotated bases) characterises the gap; a joint test shows
mean-safe rates hold sequence-mean loss at budget while 29% of positions exceed it; a pre-registered
learned router at exact bytes ties a per-token lookup table and is dominated by int8 quantization.

## Strengths

1. Unusually careful empirical hygiene: pre-registration, explicit pre-registered / exploratory /
   post hoc labels, sequence-cluster bootstrap, paired comparisons, byte-exact controls, hashes.
2. Negative results reported as negative (router ~ lookup table; int8 dominates; KL halves the gap;
   rotation effect does not transfer to DeepSeek-V2-Lite). An AE will trust the numbers.
3. External check on a production MLA checkpoint (DeepSeek-V2-Lite) and on a non-MLA cache (GPT-2).
4. The joint test (Table 6) with rate-matched uniform/shuffled references is the most convincing
   piece: it turns a per-token measurement into a per-position consequence at equal bytes.
5. Pages 1-3 are now readable: the two criteria are defined in plain words in the second paragraph of
   the Introduction, before any notation. The desk-reject clarity problem is largely fixed.

## Weaknesses (numbered, severity, fix)

**W1 (major — most likely rejection reason). "Isn't this just mean vs. max of 32 noisy numbers?"**
The paper's own pre-registered order-statistic null concludes the worst-offset rate "is what dispersed
loss changes imply by order statistics" (Sec 5.2). A generalist reads this as: the headline gap is close
to a mathematical consequence of comparing a mean with a maximum, so what is the finding? The text treats
this as a caveat; it should be the thesis. The non-obvious, useful facts are (a) per-offset changes are
dispersed around a near-zero mean with large magnitude (harm concentrated on ~4 of 32 offsets, rows
heavier-tailed than Gaussian), so (b) any mean-loss evaluation of token-wise compression is structurally
blind to per-position harm, and (c) this has a measurable consequence at equal bytes (Table 6, flips).
Fix: say this once, early, in the Introduction, as the interpretation. Suggested insertion after
"...while safety at every offset needs most of it." (Intro para 2):

> "This gap is not a property of a few unusual tokens or of the latent's geometry alone. Our
> order-statistic controls show it follows from how truncation moves a token's future losses: by
> amounts large in magnitude, scattered over a few of the next positions, and centred near zero. Any
> criterion that averages over future positions is therefore blind to it by construction, which is why
> we argue that token-wise compression should be evaluated per position."

**W2 (major). The "so what" is in the last paragraph of the paper only.** The actionable
recommendation ("report the share of positions above a per-position budget at matched bytes, not only
mean loss") appears in the Conclusion and nowhere in the abstract or contributions. A reader who stops
at page 2 does not learn what to do differently. Fix: end the abstract with one sentence, and add a
"Takeaways" sentence after the contribution bullets:

> Abstract, final sentence: "Token-wise cache compression should therefore be reported with the share
> of positions whose loss change exceeds a per-position budget at matched bytes, not with mean loss
> alone; at that standard, int8 quantization of the latent meets the budget at every position with
> half the bytes."

**W3 (major, easy to fix in text, possibly needs one rerun). Section 6 evaluates the router with
the very metric the paper argues is insufficient.** Table 8 and the pass/fail rule use mean loss vs.
random placement. Neither positions-above-eps nor the worst position is reported for the router, the
lookup table, or random placement. A careful reviewer will flag this as internally inconsistent.
Fix (preferred): add a "positions above eps" column to Table 8 for router, random placement and int8,
computed from stored per-sequence rows if available (otherwise a cheap rerun on the 24 fresh windows,
labeled post hoc). Fix (minimum): one sentence in Section 6: "The confirmation endpoint was frozen
before Section 5's per-position analysis existed and is a mean-loss endpoint; we therefore read
Section 6 only as a test of whether learned placement beats simpler placement under that endpoint."

**W4 (moderate). Section 6 dilutes the paper unless it is tied to Section 5.** As written, it is a
second, mostly negative paper (pre-registration departures, 250M-coarse failure, a post hoc 18-tier
protocol on reused windows, exploratory heuristics) occupying ~1.3 pages. It raises questions (why
the fine protocol on the same windows?) that cost reviewer goodwill and do not support the title claim.
Recommendation: shrink, do not cut. Keep ~0.5 page: the byte-exact packed cache (one sentence + the
M_packed equation), "router beats random in 3/4 but ties a lookup table", and the int8 paragraph,
which is the most practically useful result in the paper. Move Table 8 and the p-values to Appendix B.
Frame it as the consequence of Section 5: "if per-position safety needs ~3/4 of the latent for almost
every token, varying width per token has little to buy; a byte-exact learned allocator confirms this."
Cutting it entirely would remove the int8 comparison and the "what should practitioners do" answer,
and would make the change list's item 1 look like the router work was hidden; shrinking is better.

**W5 (moderate). Lab-notebook residue.**
- Repository paths in the main text and appendices: Sec 4.2 "(notes/2026-11-14_tmlr_resubmission_plan.md)";
  Appendix B/C/D/E/F cite notes/*.md and commit hashes (a4bcc7f, 080af82, 1ee1528, 010e670). Reviewers
  cannot open these. Replace with "the pre-registration plan, timestamped in the supplementary
  repository (supplement, plan.md)" and move commit hashes to a single provenance table in Appendix B.
- "computed ... in response to an internal review" (Sec 4.2): process history the change list says was
  removed. Replace with "were added after the pre-registered analyses and are post hoc."
- "the rerun missed our pre-registered reproduction check" (Sec 5.2, 5.4, Sec 7): say what the check was
  in one clause (e.g. "did not reproduce the main-run losses to the pre-registered tolerance").
- Qualifier density: "(250M, post hoc)", "(30M and 250M)", "(pre-registered; ...)" appear in nearly
  every sentence of Sec 5.2 and the abstract. Status labels belong in Table 5's "Status" column (already
  there) and in one sentence per paragraph, not per clause.

**W6 (moderate). Section 5.2 is ~3 pages of six control families in dense prose.** A generalist loses
the thread. Fix: open 5.2 with a summary table (one row per control: question, pre-registered?, result,
verdict) — Table 5 is close to this but mixes rates without verdicts. Then keep each paragraph to the
verdict + one number, and move the shared-draw nulls, the standardized-maximum description and the
"binding step" offset-location analysis to Appendix H.

**W7 (moderate). Why is eps = 0.1 nat at every position a sensible bar?** A generalist has no
intuition for 0.1 nat at a single position, and may suspect the worst-offset criterion is
unattainably strict (natural per-token loss noise is larger). The paper already holds the answer:
int8 meets the budget at every position, int4 exceeds it at ~5.5%, worst-offset-safe allocation at 4.4%.
Fix: one sentence in Sec 3.3: "0.1 nat multiplies the target token's probability by about 0.9; the
criterion is attainable in practice: per-token int8 quantization of the latent keeps every position
within it (Section 6)."

**W8 (minor). Title.** "Tail-safe" is used in the body only as a shorthand for worst-offset-safe; to
a generalist "tail" suggests rare tokens or the long tail of the data distribution, which is exactly the
reading the paper refutes (Sec 5.3: "not a few fragile tokens"). The title is catchy and the subtitle is
accurate, so keep it, but consider "Safe on Average, Not at Every Position: Token-Wise Latent Capacity
in Multi-Head Latent Attention", which states the finding without needing the definition. If kept,
the Intro's parenthetical "(tail-safe, in the title's shorthand)" is sufficient.

**W9 (minor). Figures.** Only one figure in the main text. Fig 1(a) shows three nearly identical curves
that duplicate Table 2 (fine, but low information). Fig 1(b)'s in-bar percentages are ~5 pt and
unreadable in print. Missing: the single figure a generalist most needs — one token's 32-offset loss-change
vector at its mean-safe rate (bars around zero, ~4 spikes above eps, mean line at 0.1). It would explain
W1 in one glance. Replace Fig 1(a) with that if space is tight (Table 2 already carries 1(a)'s numbers).

**W10 (minor). Abstract density.** Still ~20 numbers and many scope qualifiers. Drop the KL clause's
second half, the rotation sentence's numbers, and the "(250M, post hoc)" scopes; keep 72-79%, 15-20x,
93-97%, 29%, and the router/int8 outcome.

**W11 (minor). Broader Impact.** TMLR requires a Broader Impact Statement only where there are
significant ethical implications; for a measurement paper on cache compression its absence is not a
reason to reject. A three-sentence statement is cheap insurance and aligns with the paper's thesis:
> "Broader Impact. This work concerns evaluation of inference-efficiency methods. Its main implication
> is cautionary: compressed models judged by mean loss may degrade individual predictions, which matters
> where compressed models are deployed without per-output checks. We release no new models or data
> beyond small TinyStories checkpoints."

**W12 (minor). Code/data availability.** No availability statement in the main text; add one line
pointing to the anonymized supplement (scripts, hashes, raw 250M/DSV2-Lite records).

**W13 (minor, scope). Small models, single seed, TinyStories, confounded size/budget.** Acknowledged
honestly in Sec 7 and partly mitigated by DeepSeek-V2-Lite and GPT-2. Not fixable for January; do not
claim any scale trend (the paper already does not).

## Most likely AE rejection rationale and pre-emption

Likely rationale: "The central gap is, by the authors' own controls, largely what order statistics of
dispersed per-offset loss changes imply; the main experiments use small TinyStories models; there is no
task-level evidence that the per-position criterion matters; the method contribution (router) is
negative. Claims are supported, but the audience interest criterion is not met." (A second risk: the
paper remains too dense for a non-specialist, repeating the desk-reject reason.)

Pre-emption in text: W1 + W2 + W7 (make "averaging is structurally blind" the thesis, show it has an
equal-bytes consequence, show the per-position bar is attainable).
Pre-emption in the change list / cover letter (add to notes/2026-12-14_submission_prep.md item list):
> "8. The contribution is an evaluation result, not a method: per-token cache truncation moves future
> losses by large, dispersed, near-zero-mean amounts, so mean-loss evaluation is structurally blind to
> per-position harm (Sec 5.2-5.3), with a measurable equal-bytes consequence (Sec 5.4: 29% of positions
> over budget at the budgeted mean) and a practical conclusion (Sec 6: int8 meets the per-position budget
> everywhere at half the bytes). We include DeepSeek-V2-Lite and GPT-2 so the result does not rest on
> our TinyStories models."
Also state in the cover letter which sections a reader can skip (5.2 details, Appendix B) — AEs appreciate
a reading guide for a dense paper after a clarity desk-reject.

## Top 5 changes, ranked by acceptance gain per effort

1. **Make the thesis explicit (W1 + W2)**: insert the "averaging is structurally blind" paragraph in the
   Introduction and the recommendation sentence at the end of the abstract. Text-only, ~10 lines.
2. **Fix the Section 6 metric inconsistency (W3)**: add positions-above-eps for router / random / int8
   (or at minimum the explanatory sentence). This is the one thing a careful reviewer will call an
   internal contradiction.
3. **Shrink Section 6 to ~0.5 page and tie it to Section 5 (W4)**; move Table 8 and protocol details
   to Appendix B. Frees ~0.8 page for item 4.
4. **Add the single-token 32-offset illustration figure (W9)** and the eps intuition sentence (W7);
   enlarge Fig 1(b) labels.
5. **Remove lab-notebook residue (W5) and compress Section 5.2 with a verdict table (W6)**: no repo
   paths or commit hashes in the body, no "internal review", status labels in tables not in every clause.
   Add the Broader Impact and availability lines (W11, W12) in the same pass.

## Recommendation

- As Reviewer 3: **Leaning accept (accept with minor revisions)**. The claims are accurate, carefully
  qualified, and supported; TMLR does not require novelty or significance beyond audience interest, and
  efficiency/evaluation researchers will be interested in a well-controlled demonstration that mean-loss
  evaluation hides per-position harm. Confidence: 3/5 (outside the subfield; did not rerun code).
- As AE: would send to review (no desk reject on clarity this time), expect one reviewer to raise W1 and
  one to raise W3/W13; outcome hinges on whether the authors' framing convinces reviewers the gap is a
  finding rather than an artifact.

## Acceptance probability

- As is: ~45% (desk-reject risk ~10-15%; main risk W1 "artifact" + W3 inconsistency + small models).
- After the top-5 changes: ~65% (remaining risk is scale/TinyStories and the "is per-position 0.1 nat
  the right criterion" debate, which only a task-level evaluation would close).
