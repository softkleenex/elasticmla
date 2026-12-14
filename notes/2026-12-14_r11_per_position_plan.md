# 2026-12-14 - R11 pre-registration: per-position exceedance at matched bytes

Status: pre-registered (approved by the author 2026-12-14; committed before any R11 code exists or runs).
Implementation details that do not touch the arms, metrics or readings below (file paths, batching,
which deployed policy file each configuration uses, as fixed by experiments/fresh_confirmation_manifest.json)
are settled in code before the first run and recorded in the output JSON. Any other change is a
disclosed deviation. Note for honesty: the Table 2 windows have been examined before (Sections 5.1-5.4);
R11 pre-specifies the analysis and readings, not blindness to those windows.

## Why

All three panel reviews (notes/review_cycles/2026-12-14_19h_panel_*_review.md) independently ask the
same thing. The paper recommends evaluating token-wise compression by the share of positions above a
per-position budget at matched bytes, but it never applies that metric to the methods it compares:
the router, exact-byte random placement, the per-token lookup table, uniform truncation in coordinate
and principal-direction bases, and int8/int4. Its own Section 6 reports only mean loss. The reviews
also ask whether epsilon = 0.1 nat sits above numerical noise.

## Design (30M locally on MPS, 250M on Kaggle T4; 122M not run)

- **Windows:** the 24 windows of Table 2 (the spectrum windows). The fresh confirmation windows stay
  single-use. Every position of every window is scored, not only the probes.
- **Reference:** the full fp32 model.
- **Arms:** each arm is applied to every token, at the bytes stated.
  1. Numerical floor: the same model evaluated in fp16 (autocast), against fp32.
  2. int8 and int4 latent quantization, exactly as R4 (per-token absmax, fp16 scale, RoPE key kept).
  3. The deployed router policy at its own per-sequence bytes (coarse and fine where they exist).
  4. Exact-byte random placement at the router's bytes, 20 draws, as in Section 6.
  5. The frequency-smoothed per-token lookup table at the router's bytes, as in Appendix C.
  6. Uniform coordinate truncation at the router's mean rate (rounded; bytes reported).
  7. Uniform principal-direction truncation at the same rate, with covariance from the Section 5.5
     calibration sequences.
- **Metrics per arm:** share of positions whose loss change exceeds epsilon in {0.05, 0.10}; mean
  loss change; 95% sequence-bootstrap intervals. Paired differences: router minus random, router
  minus lookup, int8 minus router (sequence bootstrap).

## Pre-specified readings (fixed before running)

- **(a)** If the fp16 floor puts at least 0.5% of positions above 0.10 nat, epsilon = 0.10 is reported
  as near the numerical floor, and the 0.05 rows are dropped from the paper.
- **(b)** Router vs random and vs lookup are descriptive only. The confirmatory router result in
  Section 6 is unchanged whatever these show.
- **(c)** The int8-dominance statement is extended to the per-position metric if int8's exceedance
  share is below the router's, with a paired interval that excludes zero. Otherwise it is restricted
  to mean loss.
- All rows are reported whatever their sign. Nothing is retuned.

## Optional, exploratory (only if compute allows)

- **True eviction:** remove the token, including its RoPE key, as a rate below 0 on the stored 30M
  and 250M probes. Report the eviction-safe share under the mean and worst-offset criteria.

## Cost

- 30M: under 1 h on MPS.
- 250M: about 1-2 h on Kaggle T4. Needs the router policy and lookup-table files, which are already
  under experiments/contextual_router_250m/.
