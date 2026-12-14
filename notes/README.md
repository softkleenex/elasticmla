# Research log index

This is a dated lab notebook, not a curated results folder. Read chronologically; later notes
correct earlier ones. `manuscript/draft.md` is the curated, authoritative summary -- when in
doubt, trust the manuscript over any single note here.

## Superseded / historical (kept for provenance, not cited as current evidence)

- `exp0_findings.md`, `exp0_layerwise_comparison.md`, `exp0_v2_corrected_methodology.md` --
  early rank-variance methodology, superseded by v4.
- `exp0_v3_corrected_methodology.md` -- documents the off-by-one horizon bug found and fixed in v4.
  Its own v3 numbers were withdrawn.
- `contextual_router_30m_poc.md`, `contextual_router_122m_poc.md`, `global_router_poc.md` --
  pre-registration-era PoC router evaluations, superseded by the joint-rollout pipeline and the
  pre-registered fresh-window confirmation.
- `codex_review2_findings.md`, `cached_decode_prototype.md`, `packed_tiered_cache.md` --
  early implementation notes.
- `causal_heuristic_baseline_results.md` -- covers only 30M/122M causal-heuristic results; its
  own trailing "Update" section flags this and points to the complete 4-configuration tally
  (below). Read `contextual_router_250m_tier_granularity_diagnostic.md` for the full picture.

## Current, cited by the manuscript

- `2026-11-14_tmlr_resubmission_plan.md` -- **read first for the 2027 TMLR resubmission.** The
  November 2026 reframing as a measurement paper after the TMLR desk rejection (#13801, clarity):
  pre-registrations, results and disclosed deviations for analyses R1-R9 (equal-norm and
  order-statistic nulls, quantization, joint application test, KL/greedy flips, bit width, GPT-2
  per-head KV, and the exploratory DeepSeek-V2-Lite nulls that failed their reproduction check).
  Supersedes the claim framing in `submission_readiness_roadmap.md`.
- `2026-12-14_submission_prep.md` -- TMLR quota status (2026 budget spent; January depends on calendar vs
  rolling year), ICLR 2027 workshop status, the current change list for the resubmission form (supersedes
  the 2026-11-15 draft list), and the author's reread checklist.
- `2026-11-16_related_work_sweep.md` -- verified related-work sweep (32 papers) and the resulting
  novelty positioning (DynaKV and DefensiveKV are the closest prior work).

- `code_review_2026-10_corrections.md` -- **read first.** The October 2026 pre-submission code
  review: a 250M rank-grid gap (changed the 250M spectrum, basis and horizon numbers), a
  non-byte-matched causal-heuristic comparison (Section 5.4 reversed: router 6 wins / 8 ties /
  2 losses), a peak-memory harness artifact, a mislabeled pair-interaction figure, and missing
  disclosures. It supersedes the affected numbers in every note below; each affected note carries
  a dated correction banner.

- `exp0_v4_scale_comparison.md`, `exp1_122m_v4_results.md` -- corrected v4 mean/max endpoints.
- `risk_capacity_spectrum_results.md` -- the full three-scale risk-capacity spectrum (Section 5.1).
- `theory_contextual_tail_rate.md` -- the formal rate-allocation theory (Propositions 1-2).
- `fresh_confirmation_protocol.md`, `fresh_confirmation_results.md` -- 30M/122M pre-registered
  confirmation.
- `contextual_router_250m_results.md` -- the initial 250M coarse-tier confirmation (fails its own
  criterion) and its causal-heuristic table. Historically confounded with scale; see next entry.
- `contextual_router_250m_tier_granularity_diagnostic.md` -- adds the 250M-fine confirmation
  (succeeds), separates the tier-granularity confound from a pure scale effect, and gives the
  3-of-16 causal-heuristic tally across all four scale/tier configurations (withdrawn, see below).
  It was the source for the cross-scale causal-heuristic story until that comparison was found not
  to be byte-matched; the byte-matched results are in `code_review_2026-10_corrections.md`.
- `measured_cache_memory_latency.md` -- three sections, read all of them: the original T4
  benchmark (168-201x decode slowdown, root-caused to three Python loop sites); the
  post-vectorization T4 benchmark (~3x, same cache-byte/peak-memory numbers, from a different
  Lightning job); and Update 3, the in-place incremental append plus hot-path validation-sync
  removal, with both an MPS development measurement and a later **paired T4 measurement**
  (~3x -> ~2.4x at both 30M/122M, same GPU instance for before/after, bit-identical decode output)
  that **is** reflected in the manuscript.
- `horizon_capacity_prediction3.md` -- theory prediction 3 (matched-prefix horizon sweep), confirmed
  at three scales from already-published artifacts plus a T4 extension to h=128.
- `kv_cache_basis_generalization.md` -- the coordinate-basis measurement bias is not specific to
  the MLA latent: per-head truncation of an ordinary KV cache overstates the requirement by
  1.65-3.2x at all three scales of this project's models.
- `low_rank_does_not_mean_compressible.md` -- **bounds the basis result.** On public
  pretrained checkpoints (GPT-2, GPT-2 medium) the coordinate-basis overstatement is only
  1.1x, not the 1.65-3.2x seen here, and no fixed linear projection compresses the cache much
  below 50 of 64 dimensions even when 95% of the key energy sits in 8 directions. Read it
  alongside the two basis notes below; it is the control that keeps them honest.
- `public_mla_deepseek_v2_lite.md` -- **the external replication.** On the public DeepSeek-V2-Lite
  MLA latent (`d_c`=512, WikiText-103) the Section 5.1 coordinate-basis spectrum and the cancellation
  signature replicate (premium 0.704, 2.10x, 96.6%), and the basis effect shrinks from ~50 pp to
  ~11 pp. Supersedes the GPT-2 notes as the main bound on the basis result.
- `basis_dependence_prediction7.md` -- theory prediction 7 (basis dependence). **A negative result
  for Section 5.1's headline rates**: rotating the latent basis cuts the worst-offset required rate
  by 50-54 pp at all three scales.
- `pair_interaction_prediction5.md` -- theory prediction 5 (pair-interaction residuals). Additivity
  is falsified but the violation is local and modest, and grows with scale.
- `submission_readiness_roadmap.md` -- current status per claim/work-package, and the recommended
  next action. **Read this first when resuming work in a new session.**
- `literature_review.md`, `compute_fallback_policy.md`, `resources_check.md` -- process/reference
  notes still in force (credentials/compute-provider status, literature survey).
- `exp1_v6_completion.md`, `exp2_250m_completion.md`, `lightning_exp1_v3_run.md`,
  `lightning_exp1_v4_run.md` -- training-run completion records (provenance, not findings).
