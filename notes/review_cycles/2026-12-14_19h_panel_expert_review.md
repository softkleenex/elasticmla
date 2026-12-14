# TMLR Review — Reviewer 1 (KV-cache compression / MLA expertise)

**Submission:** "Mean-Safe Is Not Tail-Safe: Token-Wise Latent Capacity in Multi-Head Latent Attention"
(read from `manuscript/draft.md`; anonymized build `manuscript/latex_tmlr/main.pdf`, 20 pages incl. references/appendix)

## Summary of contributions

The paper asks how much of an MLA latent a single cached token must keep. It truncates one token's latent
(all layers, saliency-ordered coordinate prefix, RoPE key untouched) and records the signed change in
next-token cross-entropy at each of the next H=32 positions. It defines a "suffix-safe rate" r* under a
CVaR-style family of criteria, from the signed mean (k=32) to the maximum (k=1). Main findings:

1. On three TinyStories MLA models (30M/122M/250M) and DeepSeek-V2-Lite (WikiText-103, inference only),
   the worst-offset-safe rate is 72-79% of d_c. The mean-safe rate is 7-9% on the main grid and about 4-5%
   on an extended grid, where ~80% of tokens are mean-safe at rate 0. This gives ratios of 15-20x (extended
   grid) and at least 6.5x across budgets of 0.05-0.5 nat.
2. Robustness and controls. The gap holds at several budgets, under greedy flips and in GPT-2's per-head
   KV cache. It is about halved under KL and fails the authors' own criterion at δ=0.01. Order-statistic
   nulls built from each row's own mean and spread reproduce most of the worst-offset rate. Isotropic
   equal-norm noise is cheaper than truncation, and covariance-shaped noise matches it on average but not
   per token.
3. 93-97% of tokens exceed ε at some offset when kept at their mean-safe rate. A joint test (250M, 32
   probes per 384-token sequence) shows that mean-safe allocation holds the sequence-mean loss change at
   ε while 29% of positions exceed it, about the same as uniform truncation at equal bytes.
4. A basis ablation. Rotating to principal directions removes ~50 points of the worst-offset requirement
   in the small models but only ~11 in DeepSeek-V2-Lite.
5. A negative, pre-registered case study. A learned per-token router with a byte-exact packed cache beats
   exact-byte random placement in 3 of 4 configurations, but ties a per-token lookup table and is
   dominated by naive int8 quantization of the latent. The packed cache is 2.4x slower at decode.

## Strengths

- **Measurement discipline is unusually high for this subfield.** The paper uses sequence-clustered
  paired bootstraps, pre-registered decision rules with post hoc analyses labeled as such, hash-chained
  provenance, byte-exact controls, and documented departures from pre-registration. Most KV-compression
  papers report one perplexity number and a LongBench average. This paper is easy to audit.
- **Negative results are reported as negative.** The router ties a lookup table, int8 dominates, the
  250M-coarse confirmation fails, and the gap falls below criterion at KL δ=0.01. The previous "3 of 16"
  heuristic tally is withdrawn. This honesty is worth something to the field.
- **Byte-exact accounting** (Section 6, formula for M_packed) is a good template. Many token-adaptive
  methods compare at "approximately matched" budgets that silently decide the outcome. The authors show
  this happened to their own earlier comparison (−6.5% to +12.9% byte drift).
- **Real public MLA checkpoint.** Including DeepSeek-V2-Lite, the most relevant open MLA model at an
  affordable size, and reporting where it disagrees (basis effect 11 vs 50 points; premium 0.704 above
  the CI of the small models) is the right move.
- **The joint test (Table 6)** is the most useful experiment for practitioners. "Mean loss at budget, 29%
  of positions over budget, same as uniform" is a crisp, reusable statement about evaluation practice.
- **The controls are well chosen**: budget sweep, horizon, positive-part criterion, KL, flips, two noise
  nulls, order-statistic nulls and basis rotation. The authors do not over-read them. In particular, the
  admission that the worst-offset rate is "what dispersed loss changes imply by order statistics" is
  correct and important.

## Weaknesses

**W1. The headline finding is close to a statistical identity, and the paper's significance hinges on
whether the reader accepts the per-position criterion as the right object. (Major.)**
The mean of 32 signed, dispersed values versus their maximum will differ for almost any perturbation. The
authors' own order-statistic nulls reproduce the worst-offset rate to within 0.055 (Gaussian) or 0.027
(shared-draw sign null). So the result is mainly a fact about per-position CE dispersion under small
perturbations, not about MLA latents. The paper says this in Section 5.2, but the abstract and
contributions still present "worst-offset safety needs 72-79% of the latent" as the finding. That number
is (a) basis-specific, (b) budget-specific (0.26-0.87 across ε) and (c) largely produced by dispersion.

The quantity that is robust and actually new is the joint-application result: mean control does not give
positional control, and mean-criterion allocation is no better than uniform for positions. I would make
that the lead.

*Fix (textual):* Reorder the abstract and introduction so the joint per-position result and the
evaluation recommendation lead, and present the 72-79% as a basis- and budget-specific instance. State
early, not only in Section 5.2, that the worst-offset rate is largely what dispersion implies.

**W2. ε=0.1 nat per position is not calibrated against a noise floor. (Major.)**
Without a reference for how often per-position CE moves by more than 0.1 nat under harmless perturbations,
the reader cannot tell whether "tail-unsafe" means harmful. Two data points in the paper suggest the
criterion is quite strict at the per-token level:
- Dropping only the last 6.25% of channels flips the greedy token for 13.4% of probes.
- int4 per-token quantization, which most practitioners would call near-lossless, puts 5.5% of positions
  over ε. That is more than the worst-offset-safe allocation in Table 6 (4.4%).

int8 does show the criterion can be met, which is good.

*Fix (cheap, existing data):* For the 250M model, report the share of positions above ε and the
distribution of |Δ| for reference perturbations: fp16 vs fp32 cache, int8, int4, and, if available,
two adjacent training checkpoints. This places ε relative to "noise the field already accepts." One table.

**W3. The deployment regime is not tested: every token is compressed, at long range. (Major.)**
Per-token r* is measured with one token truncated and everything else at full width. The joint test
truncates 8% of positions. Real low-rank or adaptive-rank KV methods compress all tokens. The horizon
is also H=32 at contexts of 256-512, while KV compression matters at 8K-128K, where the dominant risk is
retrieval of a distant token. That is exactly the "few offsets far away" harm that a near-horizon worst
offset cannot see. The post hoc finding that the worst offset concentrates in the first four positions
suggests the measured tail is mostly local.

*Fix:*
- (Cheap, would strengthen) On 250M, report positions above ε versus bytes for all-token truncation:
  uniform coordinate, uniform PCA, int8/int4, and the router. This is the metric the conclusion
  recommends. The paper should demonstrate it across methods, not only advocate it.
- (Would strengthen) One DeepSeek-V2-Lite experiment with probes deep into a longer context (e.g., 4K)
  and far offsets, or at least a sentence scoping the claims to short-range next-token prediction.

**W4. The truncation operator is not the one practitioners use, and the headline numbers are in the
least favorable basis. (Major for framing, minor for validity.)**
Low-rank KV methods (Palu, Eigen Attention, MatryoshkaKV, DynaKV) truncate in a PCA/SVD or learned
orthogonal basis. A saliency-ordered coordinate permutation is the most restrictive nesting, as the
paper admits. In the small models rotation cuts the worst-offset requirement from ~72% to ~22%, which is
a very different practical message. On DeepSeek-V2-Lite the drop is only 11 points, and this is the most
interesting result in the paper for an MLA practitioner. The paper's argument that "the deployed packed
cache uses coordinates, so the coordinate spectrum bounds it" is circular: the packed cache is the
authors' own design choice, which Section 6 then shows is dominated.

Also, rate 0 is not eviction. The token keeps its RoPE key, so it still receives attention logits while
contributing a zero content key and value. This perturbation has its own character (part of the softmax
mass is redirected to a content-free slot), and it is the setting in which "80% of tokens are mean-safe
with no latent" is measured.

*Fix:*
- (Textual) Report PCA-basis endpoints next to the coordinate ones in the abstract and Table 2, or at
  least put DeepSeek-V2-Lite's 67% (PCA) beside 79% (coordinates).
- (Cheap) Add a true-eviction arm (mask the probe token from attention entirely) on 250M and
  DeepSeek-V2-Lite. This ties the result directly to the eviction literature (H2O/SnapKV/DefensiveKV)
  and tests whether "mean-safe at zero width" means "evictable on average."

**W5. Positioning relative to prior tail-aware work is honest, but this limits the novelty to
measurement. (Minor–major, depending on how the AE weighs significance.)**
The paper correctly concedes that "averages hide damage" is known. It cites Dutta et al. (flips),
DefensiveKV (max over queries), CriticalKV (worst-case output perturbation), Kang et al. (per-request
risk certification) and Haverbeck et al. (minimax risk). What remains is the per-token, per-offset
quantification inside an MLA latent and the joint test.

That is a legitimate TMLR contribution. But the paper should say more concretely what a method designer
should change. For example: should token-adaptive rank methods such as DynaKV be evaluated or trained
with a CVaR objective? Does DefensiveKV-style max aggregation over future queries map onto the k=1
criterion here? Is the takeaway an evaluation protocol, a training objective, or a reason to prefer
quantization over width allocation?

*Fix (textual):* Add a short "implications for method design" paragraph that answers these, using
existing numbers (int4 ≈ worst-offset allocation at about a third of the bytes; mean-criterion
allocation ≈ uniform for positions).

**W6. Section 6 (router case study) is weakly connected to the thesis. (Minor.)**
The router is trained and confirmed on mean LM loss. Table 8 reports only mean Δloss, so the section
never applies the paper's own per-position metric. As written it is a self-contained negative result
(ties a lookup table, dominated by int8, 2.4x slower) that dilutes the main message and uses about a
page.

*Fix (cheap if per-position losses were stored):* Report positions above ε for router vs lookup table vs
uniform vs int8 at the router's bytes, so the case study tests the paper's thesis. Otherwise, shorten it
and move most of it to the appendix.

**W7. Scale and data. (Minor, given what is claimed.)**
Three TinyStories models with one seed each, with size confounded with training tokens. TinyStories is
low-entropy and repetitive, so per-position loss changes may be unrepresentative. DeepSeek-V2-Lite is
one checkpoint on 384 probes, and its nulls and joint test are exploratory because a reproduction check
failed. The disagreement on the basis effect already shows the small models do not transfer on at least
one axis.

The authors scope this correctly and claim no scale trend. Still, a second public MLA checkpoint run
inference-only with the existing Kaggle pipeline would turn "one external replication" into a pattern.
Candidates: MiniCPM3-4B and Moonlight-16B-A3B (DeepSeek-V3 architecture) both use MLA, though the
authors should verify their cache layouts. Treat the small models as a controlled testbed and let the
public models carry the claims.

**W8. Missing or under-discussed related work. (Minor.)** All verified on arXiv:
- **BellowsKV** (Zhang & Chen, arXiv:2610.35023): reports that, at equal memory, reducing the dimension
  of a shared per-token latent loses far more accuracy than quantizing it. This independently
  corroborates the int8-dominance finding and should be cited in Section 6.
- **KV-COBRA** (Ha, Lee & Jeon, arXiv:2609.24298): per-head co-optimized rank and bit-width allocation;
  cite next to JoLT [60] where joint rank-bit allocation is mentioned as untested.
- **SlimKV** (Teng et al., arXiv:2610.02953): joint token-feature compression with latent KV and
  layer-adaptive rank; relevant to the "which axis to compress" discussion in Section 2.2.
- TriRoute [63] is cited, but its abstract explicitly claims better preservation of "tail-case
  robustness on rare entities, code, and arithmetic." That is a tail claim adjacent to this paper's
  thesis and should be acknowledged in "Evaluation beyond the mean."
- DynaKV [40]: the paper says DynaKV reports results "without a tail measure"; please double-check
  against its full text. Also note that DynaKV is described by its authors as post-training, while the
  draft emphasizes continued pretraining for 128M tokens. Both can be true, but word it carefully.

**W9. Presentation density. (Minor.)**
The abstract has about 20 numbers. Many sentences stack three qualifiers (model, pre-registered or
post hoc, grid floor). Section 5.2 is hard to read in one pass. The "suffix-safe rate" name (explained
as not a sequence suffix) invites confusion; "monotone-safe" or "upper-closed safe rate" would avoid the
disclaimer. Many mean-criterion numbers are grid-floor-bounded, so the reader must track which ratios
are lower bounds. A single figure of mean-safe vs worst-offset-safe rate against ε, with the floor
marked, would replace much of this prose.

## Requested changes

**Critical to acceptance**
1. Reframe the abstract, introduction and conclusion so the claims match what the controls support (W1).
   The per-position consequence (Table 6) and the evaluation recommendation lead. The 72-79% is presented
   as basis- and ε-specific, with the PCA-basis numbers beside it, especially DeepSeek-V2-Lite's 67% (W4).
   State early that the order-statistic nulls largely reproduce the worst-offset rate.
2. Calibrate ε against reference perturbations (W2). Report positions above ε for int8, int4 and
   fp16-vs-fp32 at 250M. Much of this exists already (Section 6 quantization numbers); collect it in one
   table next to Table 6.
3. Demonstrate the recommended metric (positions above ε at matched bytes) across all-token compression
   methods on at least one model (W3/W6), including the router, the lookup table, uniform coordinate and
   PCA truncation, and int8/int4. Without this, the conclusion's recommendation is asserted rather than
   shown.
4. Scope statement: claims concern short-range (H ≤ 128) next-token loss at contexts ≤ 512. Long-range
   retrieval behavior is untested (W3).

**Would strengthen the work**
5. True-eviction arm for the probe token (W4), to connect to the eviction literature and separate
   "zero content, live RoPE key" from removal.
6. A second public MLA checkpoint, inference-only (W7).
7. Shorten Section 6 or move it to the appendix if per-position router numbers are not available (W6).
8. Add BellowsKV, KV-COBRA and SlimKV; engage with TriRoute's tail claim; recheck the DynaKV
   characterization (W8).
9. An "implications for method design" paragraph (W5).
10. One summary figure of the mean vs worst-offset rate across ε with the grid floor marked, replacing
    some of the Section 5.2 prose (W9).

## Recommendation

**Major revision** (borderline with minor). **Confidence: 4/5.**

On TMLR's two criteria:
- (1) **Evidence vs claims.** The evidence is careful and largely supports the claims as hedged in the
  body. The gap is between body and abstract. The front matter still sells a basis- and budget-specific
  number, partly produced by order statistics, as the finding. This is fixable with text plus one or
  two cheap analyses on existing models and data. No new training is needed.
- (2) **Interest.** The audience exists: people who evaluate token-adaptive KV compression, MLA
  practitioners, and the growing "beyond perplexity" evaluation community. Practical impact on compressor
  design is limited, because the paper's own results show quantization dominates width allocation. The
  value is as an evaluation and measurement paper, and it should be framed that way.

**Estimated acceptance probability as is:** about 45-55%. TMLR does not reject on novelty, and the rigor
is above the field norm. The likeliest rejection path is a reviewer arguing that the main finding is an
order-statistics artifact of a strict per-position criterion in an unrealistic basis on toy models. The
current front matter makes that argument easier than it needs to be. With items 1-4 addressed, I would
expect acceptance (about 75-80%).
