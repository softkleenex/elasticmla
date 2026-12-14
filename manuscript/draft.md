# Mean-Safe Is Not Tail-Safe: Token-Wise Latent Capacity in Multi-Head Latent Attention

## Abstract

In Multi-head Latent Attention (MLA), each token caches a latent vector that every later position
reads, so shrinking one token's latent changes the loss at many future positions. Token-wise
compression is usually judged by the mean of those changes. For each token we measure its rate, the
smallest number of latent channels it must keep, under two criteria: that its mean loss change over
the next 32 positions stays within 0.1 nat (mean-safe), and that every one of those changes does
(worst-offset-safe). On three MLA models trained for this study (30M-250M parameters) and on the
public DeepSeek-V2-Lite, worst-offset safety needs 72-79% of the latent in its own coordinates (67% in
DeepSeek-V2-Lite after rotating to principal directions), while in the two models where we extended
the rate grid to zero about 80% of tokens are mean-safe with no latent content at all. Applied jointly,
mean-safe rates hold the sequence-mean loss change at the budget while 29% of positions exceed it,
about as many as uniform truncation at equal bytes. The ratio of the two rates (15-20 on the extended
grid) depends on the horizon, the budget and the grid floor; the level of the worst-offset requirement
and its joint consequence are the robust findings. The pattern holds at every loss budget we tested (250M and DeepSeek-V2-Lite), in
GPT-2's per-head KV cache and in greedy-flip rates at the loss-derived rates; it is about halved under
KL divergence and inconclusive on a bit-width axis. At their mean-safe rate 93-97% of tokens exceed the
budget at some future position; order-statistic controls show that the worst-offset requirement is
largely what dispersed, near-zero-mean loss changes imply, which an average cannot see. In a case study, a pre-registered learned router with a byte-exact
variable-width cache does no better than a per-token lookup table at equal bytes, and int8
quantization of the latent dominates it with no position above budget on our test windows. Token-wise cache
compression should therefore be evaluated by the share of positions above a per-position budget at
matched bytes, not by mean loss alone.

## 1. Introduction

The KV cache of autoregressive transformers [1] increasingly limits serving capacity. Multi-head Latent Attention
(MLA), introduced in DeepSeek-V2 [2] and retained in DeepSeek-V3 [3], shrinks the cache by storing one
low-dimensional latent per token from which per-head keys and values are reconstructed, at the same
width for every token. Giving each token only the width it needs, as adaptive computation [26, 27]
and per-token budget allocation in cache eviction [18, 20] do for other resources, first requires
knowing what "needs" means.

A cached latent is read by every later query, so truncating it changes the loss at many future
positions at once. A token can be safe in the sense that its average effect over the next $H$
positions is small, or in the stricter sense that no single future position is harmed by more than a
budget $\epsilon$. We call the first mean-safe and the second worst-offset-safe (tail-safe, in the title's
shorthand); a token's safe rate is the smallest number of latent channels it can keep and stay safe.
Per-position safety is what matters in decoding, where one changed prediction can redirect the rest of
the continuation. Compression methods are usually evaluated in the first sense, by mean loss or perplexity. Work that looks past the mean
usually frames the risk as rare, extreme cases: cache entries that matter to only a few queries [38],
or requests whose quality degrades materially [62]. Measured per token, the two senses are far apart
for almost every token. Truncating a token's latent changes its future losses by amounts dispersed
around a near-zero mean, so the mean criterion is met with almost no latent at all while safety at
every offset needs most of it.

This is the paper's thesis. Because truncation moves a token's future losses by large amounts that
fall at a few positions and roughly cancel elsewhere, any criterion that averages the loss change over
future positions is blind to that harm by construction; token-wise compression has to be evaluated per
position. Our evidence concerns short-range next-token loss, at horizons up to 128 tokens in contexts
of 256-512 tokens; long-range retrieval is untested.

That averages can hide damage is not new: there is prior evidence from answer flips at matched
accuracy [34], aggregate perplexity [35, 36], instruction following under KV-cache compression [37],
per-request risk control [62], and eviction scoring and risk analysis that look past the mean [38, 39,
52]. Per-token truncation of a nested prefix is not new either: DynaKV [40] learns it outside MLA, and
MatryoshkaKV [41] trains nested projections. What we add is the size of the gap inside MLA's latent,
measured per cached token across future offsets; controls for what produces it; and a joint
per-position test of what a mean-loss evaluation misses. Our contributions are:

- **The gap and its robustness** (Sections 5.1-5.2). On three MLA models spanning an 8x parameter range
  and on DeepSeek-V2-Lite, worst-offset safety needs 72-79% of the latent in its own coordinates
  (22-24% in principal directions in our models, 67% in DeepSeek-V2-Lite), while mean safety needs
  little or none of it. The ratio of the two rates depends on the horizon, the budget and the grid
  floor (2.3 at a 4-token horizon, 15-20 on our extended grid, at least 6.5 at every budget from 0.05 to
  0.5 nat), so the worst-offset level and the joint result below are the robust findings. The pattern
  holds in GPT-2's per-head KV cache and in greedy-flip rates at the loss-derived rates, and is about
  halved under KL divergence.
- **What the gap does and does not reflect** (Sections 5.2-5.3). It is not a few fragile tokens: at the
  mean-safe rate 93-97% of tokens exceed the budget at some offset, because the harm falls at a few of
  the 32 offsets (about 4 on average) and averaging dilutes it; letting gains cancel losses accounts
  for little of the gap. Pre-registered order-statistic nulls built from each probe's own mean and spread reproduce
  most of the worst-offset rate. Latent-shaped equal-norm noise (exploratory) costs as much as
  truncation on average but not per token.
- **The consequence** (Section 5.4). Applied jointly to 32 of the 384 positions in each 250M sequence,
  mean-safe rates hold the sequence-mean loss change at the budget (+0.10 nat) while 29% of positions
  exceed it, about as many as uniform truncation at the same bytes. Worst-offset-safe rates, measured on
  the same positions and so an in-sample allocation, leave 4.4% of positions over budget, less than half
  of what uniform truncation does at their bytes.
- **A basis caveat** (Section 5.5). The coordinate-basis rates overstate what a principal-direction
  truncation, the usual choice in low-rank KV compression, needs by about 50 points in our models but
  by 11 in DeepSeek-V2-Lite; the gap remains in either basis.
- **A byte-exact case study** (Section 6). A pre-registered contextual router with a variable-width
  packed cache beats exact-byte random placement in three of four configurations but does no better
  than a per-token lookup table (ties in three, loses in one), and int8 quantization of the latent
  dominates it on bytes. We claim no serving gains (Appendix F).

## 2. Background and Related Work

### 2.1 Multi-head Latent Attention

For hidden state $h_t$, MLA computes a compressed KV latent

$$c_t = W_{DKV}h_t \in \mathbb{R}^{d_c},$$

and reconstructs content keys and values as $W_{UK}c_t$ and $W_{UV}c_t$. A separate rotary key
$k_t^R \in \mathbb{R}^{d_R}$ carries positional information. A fixed-width MLA cache stores
$(c_t,k_t^R)$ instead of per-head keys and values; for sequence length $T$, $L$ layers and element
size $b$ its leading storage term is $bTL(d_c+d_R)$. MLA continues work that shares or compresses key-value heads [22, 23]. Several methods convert
pretrained models to MLA [4, 6, 8, 42, 43], gate latent content [7], or combine latent compression
with layer sharing and quantization [5]. A mechanistic study of a small MLA model finds that the latent
carries content rather than position and that, by SVD effective rank, it uses about 46% of its width
[9]. All of these keep one latent width per layer for every token.

### 2.2 KV-cache compression and adaptive allocation

KV-cache compression methods differ in which axis they compress. Eviction keeps a subset of tokens
[10, 11, 12, 19], with budgets that can differ by head or layer [13, 18, 20, 44]. Quantization lowers
the precision of every cached element [14, 15] or keeps important tokens at higher precision [45].
Low-rank methods project keys and values into a smaller space, uniformly or with layer-wise ranks
[16, 17, 21, 46, 47], or combine decorrelation with quantization [48]; others merge states across
layers [24] or learn per token whether to append or merge [25]; SlimKV [69] compresses along tokens
and features jointly, with latent KV states and layer-adaptive ranks.
RateQuant [54] allocates KV-cache bit widths by rate-distortion theory, and Kim [65] bounds the
per-token memory of suffix-only cache policies in a sequential source-coding frame.

**Evaluation beyond the mean.** Dutta et al. [34] find answer flips at matched accuracy and propose
KL divergence and flips as metrics; perplexity misses losses on knowledge-intensive tasks [49] and at
key tokens [35], may not exercise the compressed cache at all [36], and per-sample, benchmark and
long-context evaluations expose task- and instruction-dependent losses [37, 50, 51, 66]. Kang et al.
[62] certify eviction policies against a per-request risk target, because a small average loss can
hide requests that degrade materially. For allocation, DefensiveKV [38] aggregates each entry's
importance by its maximum over observed queries instead of the mean, CriticalKV [52] scores entries
by worst-case output perturbation, and Haverbeck et al. [39] analyze compression risk in minimax terms.
We do not claim the observation; we measure it per cached token across future offsets.

Unlike the compression methods above, we keep every token and every head, and vary the *width* of
each token's latent through a nested prefix, the same nesting idea as Matryoshka representations
[30] and of MatryoshkaKV [41]. The closest prior method is DynaKV [40], a post-training method that learns a per-token, per-layer
truncation of a PCA-initialized prefix outside MLA, fine-tuning a pretrained model on 128M tokens, and
reports perplexity and benchmark scores above fixed-rank baselines (Palu, MatryoshkaKV) without a
per-position measure. TriRoute [63] learns a per-token, per-layer KV-cache bit width jointly with
attention and expert routing, and reports that this preserves accuracy on rare entities, code and
arithmetic that perplexity-optimized routing erodes; its tail is a slice of the data, ours a set of
future positions of every token. Our design makes per-token rate the only thing that varies, which lets
us measure how much each token needs and compare allocation policies at byte-identical budgets.

## 3. Token-Wise Latent Rates

### 3.1 Nested latent prefixes

For each layer $\ell$, calibration orders the $d_c$ latent channels by gradient-times-activation
saliency, $s_{\ell,i}=\sum_t\lvert(\partial\mathcal L/\partial c_{\ell,t,i})\,c_{\ell,t,i}\rvert$ summed
over calibration tokens, giving a permutation $\pi_\ell$. A token assigned rate $r_t$ keeps the
nested prefix

$$\tilde c_{\ell,t}=c_{\ell,t}[\pi_\ell(1:r_t)]$$

and the remaining channels are zero. The decoupled RoPE key is never truncated. Section 6 stores such
prefixes in a packed cache whose bytes depend on the rates only through their sum (Appendix B).

### 3.2 Safe rates

Let $\Delta_{t,j}(r)$ be the signed change in next-token cross-entropy at future offset
$j\in\{0,\ldots,H-1\}$ when the latents of source token $t$, in every layer, are replaced by their
rate-$r$ prefixes and every other token is kept at full width. Offset $j=0$ is the prediction made at
position $t$ itself, the first one the truncated latent can affect. For a tail count $k$, let
$A_{t,k}(r)$ be the mean of the $k$ largest of the $H$ values $\Delta_{t,j}(r)$. This is the empirical
conditional value-at-risk [33] of the future-loss vector at level $\alpha=1-k/H$: $k=H$ gives the signed
mean and $k=1$ the maximum. Tilted empirical risk [53] interpolates between the same two ends. Define
the suffix-safe rate

$$r^*_{t,k}(\epsilon)=\min\{r\in\mathcal R: A_{t,k}(r')\le\epsilon\ \text{for every}\ r'\in\mathcal R,\ r'\ge r\},$$

the smallest rate from which every larger rate on the grid $\mathcal R$ is also safe (the suffix rule;
"suffix" refers to the upper end of the rate grid, not to a sequence suffix).
With the signed mean we call $r^*$ the mean-safe rate; with the maximum, the worst-offset-safe rate.

The two criteria answer different questions. The mean criterion bounds the token's total effect over
the horizon: it allows a summed loss increase of up to $H\epsilon$, spread in any way, and gains at
some offsets offset harm at others. The worst-offset criterion bounds the effect on each prediction,
which is what a per-position quality guarantee needs. Section 5.2 reports both criteria under KL
divergence, which cannot offset, and greedy-flip rates at both rates.

*Remark (ordering).* The mean of the $k$ largest elements of a fixed vector cannot decrease as $k$
shrinks, so $r^*_{t,k}(\epsilon)$ is nondecreasing as $k$ falls from $H$ to 1, for every token,
budget and grid, including the nonmonotone rate-loss curves we observe (Appendix G). The spectra of
Section 5 are therefore monotone by construction. The finding is their width; Section 5.2 tests how
much of that width any dispersed vector would produce.

The rate $r_t$ is not an intrinsic rank: rotating the latent while compensating the up-projections
($c\mapsto Qc$, $W_U\mapsto W_UQ^{-1}$) leaves the full model unchanged but not its truncations. $r_t$ is
therefore an operational rate in a chosen ordering of directions, and Section 5.5 measures how much
that choice matters.

### 3.3 Measuring safe rates

For each probed source position $t$ and each rate $r$ on the grid, we zero the channels outside the
layer's prefix at position $t$ in every layer simultaneously, keep every other position at full
width, and record $\Delta_{t,j}(r)$ for $j=0,\ldots,H-1$. We use $H=32$ and $\epsilon=0.10$ nat unless
stated otherwise. A loss increase of 0.1 nat multiplies the target token's probability by about 0.9.
The budget is reachable by a standard compressor: per-token int8 quantization of the whole latent puts
no position above it, while int4 puts about 5.5% of positions above it (Section 6). $H$ is a convention fixed before the first run, not a property of the model
(Section 5.2 varies it). Probe positions are drawn uniformly without replacement, 32 per
sequence, from the positions whose full horizon fits in the context. Calibration data, calibration
windows and evaluation windows do not overlap. The rate grid runs from 16 to $d_c$ in steps of 16 up
to 64 and steps of 32 thereafter, so every requirement is resolved up to full width; Section 5.1
extends it below 16. We report, for each tail count $k\in\{32,16,8,4,2,1\}$, the mean of $r^*_{t,k}$
over probes divided by $d_c$, and the tail-capacity premium $\mathrm{TCP}=\mathbb E[r^*_{t,1}-
r^*_{t,32}]/d_c$, the average extra width a token needs to be safe at its worst offset rather than
on average. A positive-part criterion replaces $A_{t,H}$ by the mean of $\max(\Delta_{t,j},0)$ over
the horizon, so that gains at some offsets cannot cancel harm at others.

## 4. Experimental Setup

### 4.1 Models and data

We train three decoder-only MLA language models on TinyStories [29], spanning an 8x parameter range.

**Table 1.** The three MLA language models trained for this study, all on TinyStories.

| Model | Parameters | Layers | $d_{model}$ | Heads | $d_c$ | $d_R$ | Context | Training tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MLA-30M | 30.6M | 6 | 384 | 6 | 256 | 32 | 256 | 24.6M |
| MLA-122M | 122.14M | 12 | 768 | 12 | 384 | 32 | 384 | 147.5M |
| MLA-250M | 249.27M | 16 | 1024 | 16 | 512 | 32 | 384 | 55.3M |

Final validation losses are 1.9618 (30M), 1.5662 (122M) and 1.6588 (250M); each model is used at
its final training step. The 250M model saw fewer tokens than the 122M model and has a higher loss, so every
cross-scale comparison in this paper confounds size with training budget. Each scale is probed on 24
held-out sequences with 32 positions each (768 probes).

To test the findings outside our own training runs, we apply the same probe to
the public DeepSeek-V2-Lite checkpoint [2]. It caches exactly the object studied here: a 512-wide
latent, the same $d_c$ as our 250M model, plus a 64-wide RoPE key, in a 27-layer model with 15.7B
total and 2.4B active parameters. We train nothing on it. Its text is WikiText-103 [31]: 24 test
sequences of 512 tokens after a never-probed BOS token, 16 positions each (384 probes), with 32
training sequences for calibration. The latent is truncated at every layer through a forward hook on
the normalization whose output the cache stores; the RoPE key is left intact. In float16 on two T4
GPUs every basis reproduces the unmodified loss (2.14 nats) exactly at full width.

### 4.2 Statistical protocol

The unit of inference is a sequence. Intervals are 95% sequence-cluster bootstrap intervals, and
comparisons between methods measured on the same probes or sequences use paired differences. The
budget sweep, the equal-norm and order-statistic nulls, the KL and greedy-flip spectra, the
joint-allocation test and its rate-matched references, the extended low-rank grid, and the
quantization comparisons were each specified with a decision rule and threshold in a committed
analysis plan before that analysis was run; we call these pre-registered. Several of them (the budget
sweep, the order-statistic nulls and the joint tests) were computed from, or allocated by, per-offset
records that earlier analyses had already examined, so "pre-registered" here means a pre-specified
analysis and decision threshold, not blindness to the data. One prescribed reading was not followed
verbatim; Section 5.2 states it. Analyses added afterwards are labeled: the covariance-shaped null,
added before any of its results were seen, is exploratory; the horizon, offset-location and
shared-draw analyses of Section 5.2 are post hoc. Decision rules compare point estimates with fixed
thresholds; we report intervals beside them and make no correction for multiplicity across budgets,
tail levels, models and metrics, so the results are descriptive. For the router, each configuration's
policy, sampling seed, 24 fresh evaluation sequences, control repeats, primary endpoint and success
rule were frozen in a committed protocol before its confirmation run, and a separate audit script
recomputes every router statistic from the stored per-sequence rows (Appendix B, with its two
documented departures). Code and every result artifact, each recording the SHA-256 of its inputs, are
available (end of the Appendix).

## 5. Mean-Safe Is Not Tail-Safe

### 5.1 Safe rate against tail level

**Table 2.** Mean suffix-safe rate as a fraction of $d_c$ at each tail level ($\epsilon=0.10$ nat, $H=32$), in the saliency-ordered coordinate basis, on the main grid (smallest rate 16 channels). The last rows give the share of probes whose mean criterion is met at that smallest rate, and the mean-safe rate when the grid is extended to $\{0,1,2,4,8\}$ (pre-registered; run where per-probe inputs were available). Monotonicity in $k$ holds by construction (Section 3.2). TCP is the tail-capacity premium.

| $k$ (of 32) | $\alpha=1-k/H$ | 30M | 122M | 250M | DeepSeek-V2-Lite |
|---:|---:|---:|---:|---:|---:|
| 32 (mean) | 0.000 | 9.00% | 8.22% | 7.15% | 8.22% |
| 16 | 0.500 | 21.47% | 23.00% | 22.12% | 22.92% |
| 8 | 0.750 | 39.65% | 39.52% | 38.60% | 40.14% |
| 4 | 0.875 | 55.75% | 54.22% | 54.16% | 56.86% |
| 2 | 0.938 | 66.94% | 65.56% | 64.95% | 70.69% |
| 1 (max) | 0.969 | 74.07% | 72.92% | 71.78% | 78.65% |
| TCP | | 0.651 | 0.647 | 0.646 | 0.704 |
| Mean criterion met at rate 16 | | 87% | 83% | 81% | 72% |
| 32 (mean), extended grid | | 3.77% | | 4.67% | |
| Mean criterion met at rate 0 | | 82% | | 78% | |

To keep its average future-loss increase under 0.1 nat, a token needs on average 7-9% of the latent
on the main grid; to keep the increase under 0.1 nat at each of its next 32 positions, it needs
72-79%. The first number is mostly the grid's smallest rate: 81-87% of probes in our models, and 72%
on DeepSeek-V2-Lite, meet the mean criterion there. Extending the grid below 16 at 30M and 250M
(pre-registered) lowers the
mean-safe rate to 3.8% and 4.7%. For 82% and 78% of probes the mean criterion is met at rate 0, with
all of the token's latent content removed: the token keeps its RoPE key, so it still receives
attention, but contributes no content to keys or values. The worst-offset rate does not
change (71.7% at 250M). On the extended grid the ratio is about 20 at 30M and 15 at 250M; on the
main grid it is 8.2 and 10.0, lower bounds. The premium is 0.646-0.651 in our three models (Figure
1(a)); because its mean end sits at a grid floor, the similarity concerns the worst-offset end.

DeepSeek-V2-Lite gives a similar spectrum, somewhat heavier at the far tail. Its premium, 0.704
(95% CI [0.676, 0.731]), is above the 0.646-0.651 of our three models and the intervals do not
overlap, so we claim a similar shape and magnitude, not the same value; its mean-safe rate is an upper
bound and its premium a lower bound.

The gap is not specific to MLA's latent or to our TinyStories models. In GPT-2 [32], which caches
per-head keys and values, a pre-registered probe truncates the probe token's cached keys and values,
in every head and layer, to a prefix of that head's principal directions, on 768 WikiText-2 [31]
positions with the same $H$ and $\epsilon$. The mean-safe rate is 0.114 of the head width (95% CI
[0.105, 0.125]; 74% of probes at the grid's smallest rate, 4 of 64) and the worst-offset rate 0.705
([0.687, 0.723]), a ratio of at least 6.2. Because this probe truncates in principal directions, its
absolute rates compare with the rotated-basis rates of Section 5.5, not with Table 2.

**Figure 1.** (a) Normalized suffix-safe rate against upper-tail level $\alpha=1-k/H$ for the three
trained models on the main grid, with paired sequence-bootstrap 95% bands. (b) Signed mean, positive-part mean and maximum loss change at the rate
that is safe under the signed-mean criterion, annotated with the fraction of probes having at least one
future offset above $\epsilon$; both means are far below the maximum, so the harm falls at a few offsets
of almost every probe. Source: `figures/elasticmla_risk_spectrum.pdf`.

### 5.2 What the gap does and does not reflect

The mean of the $k$ largest of 32 signed values grows as $k$ shrinks for any vector, and per-token
cross-entropy moves by more than 0.1 nat under many small perturbations. Part of the gap could
therefore be produced by the budget, the horizon, the metric, dispersion alone, or perturbation size
rather than truncation. In brief: the gap holds at every budget from 0.05 to 0.5 nat (250M and
DeepSeek-V2-Lite); its ratio grows with the horizon while the worst-offset rate rises far less (0.55-0.74,
250M, post hoc); it is about halved under KL divergence and falls below our criterion at 0.01 nat;
order-statistic nulls reproduce most of the worst-offset rate; and truncation costs more than isotropic
noise of equal norm and matches latent-shaped noise only on average. On a bit-width rate axis the gap is
inconclusive by our pre-registered thresholds (Appendix H). The order-statistic nulls show what the
observed dispersion implies; they cannot by themselves rule out that the gap is the mean against the
maximum of any noisy values. The evidence against a purely mechanical reading is that int8 quantization
of the latent moves no position above $\epsilon$ (Section 6), so per-position losses are not saturated
by small perturbations, and that isotropic noise of equal norm needs less rate than truncation at the
worst offset.

**Budget.** Table 3 recomputes the endpoints from the stored per-offset records of the 250M model and
DeepSeek-V2-Lite at four budgets; at $\epsilon=0.10$ it reproduces Table 2 exactly. The pre-registered
criterion for a large gap, a worst-offset rate at least 3 times the mean-safe rate, holds at every
budget on both models, with ratios of 6.5-12.8 on the main grid. These ratios are lower bounds:
the share of 250M probes whose mean criterion is met at the grid's smallest rate grows from 66% at
$\epsilon=0.05$ to 81%, 95% and more than 99% at 0.10, 0.20 and 0.50, which is also why the ratio stops rising at
0.50. The absolute premium is budget-specific: at 250M it falls from 0.733 at $\epsilon=0.05$ to 0.231
at $\epsilon=0.50$.

**Table 3.** Mean suffix-safe rate (fraction of $d_c$) under the mean ($k=32$) and worst-offset ($k=1$) criteria at four budgets, recomputed from stored per-offset records on the main grid (smallest rate 16 channels, 0.031 of $d_c$ for both models). Ratio is max over mean; because most mean-criterion rates sit at the grid floor, each ratio is a lower bound.

| $\epsilon$ (nat) | 250M mean | 250M max | Ratio | TCP | DSV2-Lite mean | DSV2-Lite max | Ratio | TCP |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 0.133 | 0.866 | 6.5 | 0.733 | 0.139 | 0.935 | 6.8 | 0.796 |
| 0.10 | 0.071 | 0.718 | 10.0 | 0.646 | 0.082 | 0.787 | 9.6 | 0.704 |
| 0.20 | 0.040 | 0.514 | 12.8 | 0.474 | 0.048 | 0.549 | 11.5 | 0.501 |
| 0.50 | 0.031 | 0.263 | 8.4 | 0.231 | 0.032 | 0.276 | 8.7 | 0.244 |

**Horizon.** The mean criterion averages over $H$ offsets, so it loosens as $H$ grows; the
worst-offset criterion does not. Table 4 recomputes both rates at 250M with only the first $H'$
offsets of each probe, and from the separate $H=128$ run (post hoc). The worst-offset rate rises
slowly, from 0.547 at $H'=4$ to 0.743 at $H'=128$, while the mean-safe rate falls from 0.238 to 0.032,
so the ratio grows from 2.3 to 23. What is stable is the worst-offset requirement itself: a token
must keep more than half of its latent to be safe at each of even its next four predictions. Where
that criterion binds, the largest loss change falls within the first four offsets for 49% of probes,
against 13% if it were uniform; excluding $j=0$ leaves the worst-offset rate almost unchanged (0.700).

**Table 4.** Effect of the horizon at 250M (post hoc): mean suffix-safe rate under the mean ($k=H'$) and worst-offset ($k=1$) criteria using the first $H'$ offsets, with the share of probes whose mean criterion is met at the grid floor. Rows marked * come from the separate $H=128$ run, whose probe positions differ.

| $H'$ | Mean-safe | Worst-offset-safe | Ratio | Mean criterion at floor |
|---:|---:|---:|---:|---:|
| 4 | 0.238 | 0.547 | 2.3 | 51% |
| 8 | 0.181 | 0.639 | 3.5 | 59% |
| 16 | 0.122 | 0.690 | 5.6 | 68% |
| 32 | 0.071 | 0.718 | 10.0 | 81% |
| 32* | 0.065 | 0.716 | 11.0 | 84% |
| 64* | 0.040 | 0.731 | 18.2 | 94% |
| 128* | 0.032 | 0.743 | 23.2 | 99% |

**Cancellation criterion.** If the gap came only from letting gains at some offsets cancel harm at
others, a criterion that counts only harm would close it. At 250M the positive-part criterion of
Section 3.3 needs 0.103 of $d_c$, against 0.071 for the signed mean and 0.718 for the worst offset, so
cancellation accounts for little of the gap.

**A metric that cannot offset.** The change in target-token cross-entropy can be negative. The KL
divergence from the full model's next-token distribution to the truncated one cannot. On the same
30M and 250M probes we recomputed $r^*$ with the per-offset KL in place of the loss change, at a
pre-registered primary budget $\delta=0.05$ nat (Table 5). The worst-offset rate is 4.50 times the
mean-safe rate at 30M (0.490 against 0.109 of $d_c$) and 4.58 times at 250M (0.451 against 0.099),
which meets the pre-registered criterion of at least 3 but is about half the ratio under the signed
loss. These are lower bounds too (81% and 70% of probes at the floor). At $\delta=0.10$ the ratios are
4.53 and 5.84. At $\delta=0.01$, the least floored budget (35% and 30%), the ratios fall to 2.58 and
2.44, below the criterion. We did not compute a flip-based safe rate; instead we measured greedy
flips, which Dutta et al. [34] propose as a metric alongside KL, at the two loss-based rates. At the
mean-safe rate, 74.6% (30M) and 77.3% (250M) of probes
change the greedy token at least once within 32 offsets (4.4% and 5.3% of all offsets); at the
worst-offset-safe rate, 19.1% and 25.0% do. Flips are sensitive to near-ties: at 250M, dropping only
the last 6.25% or 12.5% of the channels already flips 13.4% and 20.7% of probes.

**Order statistics.** To ask how much of the worst-offset requirement dispersion alone implies, we
replaced, for each 250M probe and rate, the 32 deltas by 32 independent Gaussian draws with that
row's own mean and standard deviation, and recomputed $r^*$ (Table 5). At $k=1$ the Gaussian null
needs 0.663 of $d_c$ against the observed 0.718, a paired difference of 0.055 [0.044, 0.065], within
the pre-registered 0.10. The pre-registered sign-randomized null, which keeps each row's absolute
deviations from its mean and randomizes only their signs, needs 0.758, 0.040 above observed (the 0.10 threshold was stated for the
Gaussian null). By our pre-registered reading, the worst-offset requirement is what dispersed loss
changes imply by order statistics; we make no claim that it depends on which offsets are harmed. The Gaussian
null overshoots the middle of the spectrum (by 0.131 and 0.104 at $k=16$ and 8). Both pre-registered
nulls draw fresh noise at every rate, which the suffix rule penalizes, because the highest rate that
fails by chance sets $r^*$. Drawing one noise vector per probe and reusing it at
every rate (post hoc) lowers the Gaussian null to 0.621 at $k=1$, observed minus null 0.097
[0.086, 0.109], an interval that straddles the pre-registered 0.10 threshold, so the Gaussian reading is
sensitive to the per-rate redraw; it brings the sign-randomized null
within 0.035 of the observed rate at every tail level (0.027 [0.013, 0.042] at $k=1$). The observed
rows are heavier-tailed than Gaussian (standardized maximum 3.3 against 2.1 standard deviations), and
the spectrum is nearly reproduced from the magnitudes of the per-offset deviations alone.

**Equal-norm perturbations.** At 30M and 250M we replaced truncation by a perturbation of the same
size, adding to the full latent, in all layers at once, a random vector with the norm of that layer's
discarded channels. One direction is drawn per probe and layer and kept fixed while its norm follows
the truncation schedule over the rate grid. Under the mean criterion the null is within the
pre-registered 0.10 of truncation, so by the prescribed reading the mean-safe rate reflects loss
sensitivity to perturbations of that norm, not the information in the dropped channels. We state that
reading but give it little weight, because it could not have failed on this grid: truncation's
mean-safe rate is already within 0.04 of the grid floor, and the isotropic null sits at the floor
(0.0625 at 30M, 0.031 at 250M). At $k=1$ the pre-registered isotropic null
needs 0.566 and 0.434, which is 0.175 [0.148, 0.202] and 0.284 [0.264, 0.304] less than truncation:
at the worst offset, truncation is harsher than isotropic noise of equal norm, so the norm of what is
removed does not by itself set the requirement. Because isotropic noise may fall partly in directions
the up-projections ignore, we also drew the perturbation from each layer's latent covariance
(exploratory). On average this null matches truncation at every tail level: at $k=1$ it needs 0.737
and 0.703 (paired differences $-0.003$ [$-0.027$, $+0.019$] and $-0.015$ [$-0.034$, $+0.005$]). It does
not match per token: the per-probe correlation of its worst-offset rate with truncation's is 0.44 and
0.48, no higher than for isotropic noise (0.41 and 0.45).

**Table 5.** Controls for the spectrum endpoints at $\epsilon=0.10$ nat: mean suffix-safe rate (fraction of $d_c$) under the mean and worst-offset criteria. KL rows use budget $\delta=0.05$ nat on KL(full $\Vert$ truncated). Equal-norm nulls and KL at 30M and 250M (768 probes each); order-statistic nulls at 250M from the stored records. Mean-criterion values at or near the grid floor (0.0625 at 30M, 0.031 at 250M) are upper bounds.

| Model | Changes from | Status | $k=32$ (mean) | $k=1$ (max) |
|---|---|---|---:|---:|
| 30M | truncation (observed) | | 0.090 | 0.741 |
| 30M | truncation, measured by KL | pre-registered | 0.109 | 0.490 |
| 30M | isotropic equal-norm perturbation | pre-registered | 0.0625 | 0.566 |
| 30M | covariance-shaped equal-norm perturbation | exploratory | 0.067 | 0.737 |
| 250M | truncation (observed) | | 0.071 | 0.718 |
| 250M | truncation, measured by KL | pre-registered | 0.099 | 0.451 |
| 250M | isotropic equal-norm perturbation | pre-registered | 0.031 | 0.434 |
| 250M | covariance-shaped equal-norm perturbation | exploratory | 0.033 | 0.703 |
| 250M | Gaussian draws, each row's mean and s.d. | pre-registered | 0.108 | 0.663 |
| 250M | Gaussian, one draw shared across rates | post hoc | 0.080 | 0.621 |
| 250M | sign-randomized deviations | pre-registered | 0.108 | 0.758 |
| 250M | sign-randomized, one draw shared across rates | post hoc | 0.084 | 0.691 |

On DeepSeek-V2-Lite the same nulls are exploratory only, because the rerun reproduced the main run's
per-probe rates on 93% of probes rather than the pre-registered 99%; within that run they point the
same way (Appendix H).

### 5.3 Almost every token is harmed at some offset

If the gap were caused by a few catastrophic tokens, most tokens that are safe on average would also
be safe at every offset. They are not. At the rate that is safe under the mean criterion, 93.1%
(30M), 94.1% (122M) and 96.1% (250M) of probes still have at least one future offset whose loss
increase exceeds $\epsilon$, and the positive-part mean loss is 2.05x, 2.31x and 2.15x the signed mean
(Figure 1(b)). DeepSeek-V2-Lite shows the same signature: 96.6% of probes and 2.10x. Truncating a
token's latent hurts some future predictions and helps others; cancellation lowers the mean, but even
the harm-only mean is small because the harm falls at a few offsets: at the mean-safe rate, a probe has
on average 3.4 (30M), 4.1 (122M) and 4.1 (250M) of its 32 offsets above $\epsilon$. A mean-criterion allocation therefore under-provides for almost every token at some
offset, not for a few rare ones.

### 5.4 Joint application: the mean is controlled, positions are not

Every rate above is measured by truncating one token at a time. A pre-registered test at 250M applies
them jointly. It truncates all 32 probe positions (of 384) of each of the 24 evaluation sequences in
every layer, each at its own mean-safe rate and then each at its own worst-offset-safe rate, keeps the
other positions at full width, and measures the loss change at every position after the first probe. As references at the same bytes, a second
pre-registered run gives every probe position the sequence's mean rate, rounded (uniform; equal bytes
up to rounding), or permutes the sequence's own rates across its probe positions (shuffled; exactly
equal bytes). All three use the main-grid rates (Table 6). The "own" allocations use safe rates
measured on these same positions and future tokens, so they are in-sample oracle allocations, which
favours them over the references.

**Table 6.** Joint truncation of all 32 probe positions per sequence (250M, 24 sequences, $\epsilon=0.10$ nat). "Own" uses each position's own safe rate; "uniform" and "shuffled" spend the same rate sum (uniform up to rounding). The maximum is the largest single-position loss change per sequence, averaged over sequences. Brackets: 95% sequence-bootstrap intervals.

| Allocation | Mean probe rate | Sequence-mean loss change | Positions above $\epsilon$ | Maximum position change |
|---|---:|---:|---:|---:|
| Mean-safe, own | 0.071 $d_c$ | +0.102 [0.093, 0.111] | 28.6% [27.6, 29.7] | +4.64 [3.92, 5.60] |
| Mean-safe, uniform | 0.071 $d_c$ | +0.134 [0.120, 0.148] | 29.3% [28.0, 30.8] | +6.43 [5.65, 7.33] |
| Mean-safe, shuffled | 0.071 $d_c$ | +0.138 [0.123, 0.153] | 29.1% [27.8, 30.7] | +6.65 [5.80, 7.60] |
| Worst-offset-safe, own | 0.718 $d_c$ | $-0.005$ [$-0.007$, $-0.004$] | 4.4% [3.8, 5.0] | +0.41 [0.32, 0.52] |
| Worst-offset-safe, uniform | 0.718 $d_c$ | +0.008 [0.005, 0.010] | 9.7% [9.0, 10.4] | +1.15 [0.95, 1.37] |
| Worst-offset-safe, shuffled | 0.718 $d_c$ | +0.016 [0.010, 0.022] | 11.2% [10.2, 12.1] | +2.39 [1.61, 3.35] |

The joint sequence-mean change under the mean-safe allocation, +0.102 nat, is within the
pre-registered $2\epsilon$, a pre-specified tolerance rather than a derived bound.
Yet 28.6% of positions exceed the budget, and the worst position in a sequence loses 4.64 nat on
average. That fraction is a property of the small total rate, not of how the mean criterion places it:
uniform truncation at the same bytes leaves 29.3% of positions above $\epsilon$ (paired difference
$-0.7$ points [$-1.4$, $-0.1$], within our pre-registered 5-point tolerance; the interval excludes zero,
so the mean criterion is very slightly better than uniform, not worse). The mean criterion does
place rate usefully for the mean and the maximum (+0.102 against +0.134 nat; 4.64 against 6.43). In sample, the
worst-offset criterion places it usefully for positions: at its bytes it leaves 4.4% of positions above
$\epsilon$, against 9.7% for uniform and 11.2% for shuffled placement (paired difference $-5.4$ points
[$-6.3$, $-4.4$], past our 5-point threshold by its point estimate but not by its whole interval), with
a worst position of 0.41 nat. Worst-offset safety does not fully compose either:
each probe is individually safe at every offset, but jointly 4.4% of positions still exceed $\epsilon$.

The joint test on DeepSeek-V2-Lite, at its main-run per-probe rates, is exploratory because its rerun
failed the same reproduction check as its nulls. It shows the same pattern: the mean-safe allocation changes mean loss by 0.051 nat
while 22.1% of positions exceed $\epsilon$ and the worst position loses 4.22 nat; the worst-offset-safe
allocation cuts this to 2.2% and 0.44 nat. No rate-matched references were run on it.

### 5.5 How much of the tail requirement is the basis?

Every rate above is measured in the model's own latent coordinates, ordered by saliency: a
permutation, the most restricted choice of nested directions. Truncating in a principal-direction
basis is the usual choice in low-rank KV compression [16, 21, 40, 41, 48], and RoLaQ rotates the MLA
latent before quantizing it [58]. We reran the identical probe in rotated orthonormal
bases calibrated on the same tokens: principal directions of $\mathbb E[cc^\top]$ ("pca"),
eigenvectors of the first-order loss-effect form $\mathrm{sym}(\mathbb E[gc^\top])$ ("grad"), and
principal directions in the metric the up-projections apply to the latent ("model metric"). The
rotation is folded into the weights, so it leaves the full-width model unchanged and makes a prefix
mask a projection onto the leading directions (Appendix D).

**Table 7.** Worst-offset safe rate in the coordinate basis and after rotating the latent to principal directions, with the paired per-probe fall (95% CI shown for DeepSeek-V2-Lite).

| Model | Coordinate basis, max | Principal directions, max | Paired fall (points) |
|---|---:|---:|---:|
| 30M | 74.07% | 23.56% | 50.5 |
| 122M | 72.92% | 23.25% | 49.7 |
| 250M | 71.78% | 21.89% | 49.9 |
| DeepSeek-V2-Lite | 78.65% | 67.34% | 11.3 [9.1, 13.5] |

In our three models (Table 7) rotation removes about 50 points of the worst-offset requirement at
every scale, with paired intervals far from zero; in DeepSeek-V2-Lite it removes 11.3 points, and 59 of
384 probes still need the entire latent (106 in coordinates). Rotation helps at every tail level in
every model, but the size of the effect does not transfer (Appendix D).

The simplest reading is that our small TinyStories models are unrepresentatively compressible in a
rotated basis, consistent with the low effective rank reported for another small MLA model [9], and
that in a production-trained MLA model the tail requirement is mostly a property of the latent code
itself. In a rotated basis the gap itself remains: our GPT-2 probe (Section 5.1) truncates in
principal directions and still finds a ratio of 6.2, and DeepSeek-V2-Lite's principal-direction
spectrum has a ratio of 13 (Appendix D). The packed cache and router of Section 6 use the coordinate basis, so the
coordinate-basis spectrum is the relevant one for them, with one difference: the probe truncates
layer 0 as well, while the packed cache keeps layer 0 at full width.

## 6. Case Study: A Learned Router at Exact Bytes

Learned per-token cache allocation exists for rank [40] and for bit width [63]. We evaluate one such
allocator at exactly matched bytes. Its pre-registered endpoint is mean loss, frozen before this
paper's per-position analysis existed, and its per-position exceedance was not measured; this section
therefore tests only whether learned placement beats simpler placement under that endpoint.

**Setup.** A packed cache stores each token's saliency-ordered prefix, with layer 0 at full width;
its bytes depend on the rates only through their sum, so equal rate sums give identical bytes
(Appendix B). A two-layer MLP reads the state entering layer 1 and picks one of 4, 14 or 18 tiers per
token for all later layers, trained with the base model frozen on language-model loss plus a rate
penalty (Appendix A). A configuration passes when the 95% interval of the paired loss difference
against random placement at the router's exact per-sequence bytes lies below zero.

**Table 8.** Pre-registered fresh-window confirmations of the router against exact-byte random placement, 24 sequences per configuration. Wins count sequences on which the router has the lower loss.

| Configuration | Mean rate | Bytes vs full MLA | $\Delta$loss vs full | Router $-$ random | 95% CI | Wins | Result |
|---|---:|---:|---:|---:|---:|---:|---|
| 30M, 4 tiers | 145.78 / 256 | 68.80% | +0.1001 | **-0.01959** | [-0.02911, -0.00938] | 20/24 | pass |
| 122M, 14 tiers | 206.93 / 384 | 61.46% | +0.1823 | **-0.03251** | [-0.04575, -0.01958] | 21/24 | pass |
| 250M, 4 tiers | 317.15 / 512 | 66.82% | +0.1158 | +0.00190 | [-0.00222, +0.00610] | 13/24 | **fail** |
| 250M, 18 tiers | 278.67 / 512 | 60.19% | +0.1659 | **-0.01165** | [-0.01911, -0.00394] | 17/24 | pass |

**Results.** The router passes at 30M and 122M, fails at 250M with four tiers, and passes with 18
tiers under a protocol designed after the coarse result and run on the same windows, which is weaker
evidence (Appendix B); we do not combine the four into one multi-scale claim. Placement matters
(permuting the router's own tiers is worse everywhere; Appendix C), but random placement is a weak
baseline. At exactly the router's bytes, a frequency-smoothed per-token lookup table fitted to the
router's own decisions ties it in three configurations and beats it in the fourth, and inverse token
frequency ties it in three and beats it at 250M with four tiers by 0.0071 nat [0.0028, 0.0114] (both
exploratory; Appendix C). We have no evidence that context beyond the current token helps.

**Against quantization.** On the 24 windows of Table 2, per-token symmetric absmax quantization of
the latent, without tuning (RoPE key in full precision, one fp16 scale per token and layer), costs
almost nothing. int8 stores the latent in 0.504 (30M) and 0.502 (250M) of its fp16 bytes, with mean
loss changes of at most 0.0001 nat in magnitude and no position above $\epsilon$; int4 uses 0.254 and
0.252, with +0.0007 and +0.0018 nat and 5.6% and 5.5% of positions above $\epsilon$. The router's packed cache stores 60-69% of full-MLA bytes (whole cache,
including the RoPE key) at +0.10 to +0.18 nat, so int8 quantization dominates it on bytes: counting the RoPE key and scales in fp16,
int8 stores 0.56 (30M) and 0.53 (250M) of a full fp16 MLA cache. This is in line with
work that stores the MLA latent in FP8 [55, 56] or fewer bits [57, 58, 59, 64], and with BellowsKV
[67], which finds that at equal memory, reducing the dimension of a shared per-token latent loses far
more accuracy than quantizing it. We did not test
quantizing the packed cache itself, or allocating rank and bit width jointly [60, 68]. The packed cache
also brings no peak-memory or throughput gain and decodes 2.4x slower per step (Appendix F).

## 7. Limitations

**Scale and data.** Our three models are small and trained on TinyStories, with one checkpoint, one
training run and one router seed each; intervals do not include training variability, and model size
is confounded with training budget. The external replication on DeepSeek-V2-Lite covers the
spectrum, the budget sweep and the basis ablation on one checkpoint, one text distribution and 384
probes; the router was not run on it, and its nulls and joint test are exploratory because the rerun
did not reproduce the main-run rates to the pre-registered tolerance (Appendix H). The GPT-2 check
covers only the spectrum endpoints, in principal directions of a per-head KV cache. The controls of
Section 5.2 and the extended low-rank grid were run at 30M and 250M (and partly on DeepSeek-V2-Lite),
not at 122M.

**Scope.** All results concern short-range next-token loss under teacher forcing, at horizons up to
128 tokens and context lengths of 256-512 tokens. Long-range retrieval, where a distant token may
matter at a single far position, is untested.

**Metric.** The gap is measured on next-token cross-entropy and, at 30M and 250M, on KL divergence;
greedy flips were measured only at the two loss-derived rates. Under KL it is about half as large as under the signed loss, and at $\delta=0.01$
nat it falls below our criterion. KL measures how far the output distribution moves, not whether it
gets worse [61], and greedy flips include near-ties. None of these is a task-level or generation-level evaluation.

**What the nulls show.** The order-statistic nulls (250M only) show that the worst-offset rate
follows from the size and shape of the per-offset deviations, not where those deviations come from;
the equal-norm nulls use one random direction per probe and layer. Neither shows that the dropped
channels are uninformative in general.

**What $r^*$ is.** Rate-loss curves are frequently nonmonotone (Appendix G), so $r^*$ is a
conservative suffix rule on a discrete grid (0.718 at 250M, against 0.693 under a first-crossing
rule), not an intrinsic rank. It measures isolated single-token truncation; joint truncation interacts
locally (Appendix E), and the joint test of Section 5.4 covers one model and one placement of 32 probes
per sequence.

**Router and auditability.** The router's pre-registered endpoint was mean loss, registered before
the per-position thesis of this paper, and its per-position exceedance was not measured. The 250M-fine
confirmation reused windows whose coarse-grid outcomes had
been seen, the heuristic comparisons are exploratory, and we have not compared against eviction
baselines or combined the packed cache with quantization. For 30M and 122M only hash-verified
aggregate spectrum summaries survive, so those spectra cannot be re-audited per probe.

## 8. Conclusion

At $\epsilon=0.1$ nat and a 32-token horizon, keeping each of a token's next 32 losses within budget
costs 72-79% of the MLA latent in its own coordinates, while keeping their mean within budget costs
almost nothing, for almost every token. The level of that requirement is stable across horizons
and models; the ratio is not, and a rotated basis lowers the level by about 50 points in our
small models but by 11 in DeepSeek-V2-Lite. Applied jointly, mean-safe rates hold the sequence-mean
loss change at the budget while 29% of positions exceed it. Averaging over future positions cannot see
this harm, so token-wise compression should be reported with the share of positions above a
per-position budget at matched bytes, not only with mean loss. By that standard int8 quantization of
the latent meets the budget at every position, and our learned router, which does no better than a
per-token lookup table at equal bytes, is dominated by it.

## References

[1] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser and
I. Polosukhin, "Attention Is All You Need," NeurIPS, 2017.

[2] DeepSeek-AI, "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language
Model," arXiv:2405.04434, 2024.

[3] DeepSeek-AI, "DeepSeek-V3 Technical Report," arXiv:2412.19437, 2024.

[4] T. Ji et al., "Towards Economical Inference: Enabling DeepSeek's Multi-Head Latent Attention in
Any Transformer-based LLMs," ACL, 2025.

[5] Z. Yang et al., "Lossless KV Cache Compression to 2%," arXiv:2410.15252, 2024.

[6] F. Meng, P. Tang, Z. Yao, X. Sun and M. Zhang, "TransMLA: Migrating GQA Models to MLA with Full
DeepSeek Compatibility and Speedup," NeurIPS, 2025.

[7] Z. Cai et al., "EG-MLA: Embedding-Gated Multi-head Latent Attention for Scalable and Efficient
LLMs," arXiv:2509.16686, 2025.

[8] Z. Zhou et al., "CARE: Covariance-Aware and Rank-Enhanced Decomposition for Enabling Multi-Head
Latent Attention," ICLR, 2026.

[9] D. S et al., "Through the Bottleneck: How Multi-head Latent Attention Separates Content from
Position in Language Models," arXiv:2607.23054, 2026.

[10] Z. Zhang et al., "H$_2$O: Heavy-Hitter Oracle for Efficient Generative Inference of Large
Language Models," NeurIPS, 2023.

[11] G. Xiao, Y. Tian, B. Chen, S. Han and M. Lewis, "Efficient Streaming Language Models with
Attention Sinks," ICLR, 2024.

[12] Y. Li et al., "SnapKV: LLM Knows What You are Looking for Before Generation," NeurIPS, 2024.

[13] Z. Cai et al., "PyramidKV: Dynamic KV Cache Compression based on Pyramidal Information
Funneling," arXiv:2406.02069, 2024.

[14] Z. Liu et al., "KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache," ICML, 2024.

[15] C. Hooper et al., "KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache
Quantization," NeurIPS, 2024.

[16] C.-C. Chang et al., "Palu: Compressing KV-Cache with Low-Rank Projection," ICLR, 2025.

[17] R. Zhang et al., "LoRC: Low-Rank Compression for LLMs KV Cache with a Progressive Compression
Strategy," arXiv:2410.03111, 2024.

[18] Y. Feng et al., "Ada-KV: Optimizing KV Cache Eviction by Adaptive Budget Allocation for
Efficient LLM Inference," NeurIPS, 2025.

[19] Z. Liu et al., "Scissorhands: Exploiting the Persistence of Importance Hypothesis for LLM KV
Cache Compression at Test Time," NeurIPS, 2023.

[20] S. Ge et al., "Model Tells You What to Discard: Adaptive KV Cache Compression for LLMs," ICLR,
2024.

[21] U. Saxena et al., "Eigen Attention: Attention in Low-Rank Space for KV Cache Compression,"
Findings of EMNLP, 2024.

[22] N. Shazeer, "Fast Transformer Decoding: One Write-Head is All You Need," arXiv:1911.02150,
2019.

[23] J. Ainslie et al., "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head
Checkpoints," EMNLP, 2023.

[24] A. Liu et al., "MiniCache: KV Cache Compression in Depth Dimension for Large Language Models,"
NeurIPS, 2024.

[25] P. Nawrot et al., "Dynamic Memory Compression: Retrofitting LLMs for Accelerated Inference,"
ICML, 2024.

[26] A. Graves, "Adaptive Computation Time for Recurrent Neural Networks," arXiv:1603.08983, 2016.

[27] D. Raposo et al., "Mixture-of-Depths: Dynamically Allocating Compute in Transformer-Based
Language Models," arXiv:2404.02258, 2024.

[28] Y. Bengio, N. Léonard and A. Courville, "Estimating or Propagating Gradients Through
Stochastic Neurons for Conditional Computation," arXiv:1308.3432, 2013.

[29] R. Eldan and Y. Li, "TinyStories: How Small Can Language Models Be and Still Speak Coherent
English?," arXiv:2305.07759, 2023.

[30] A. Kusupati et al., "Matryoshka Representation Learning," NeurIPS, 2022.

[31] S. Merity, C. Xiong, J. Bradbury and R. Socher, "Pointer Sentinel Mixture Models," ICLR, 2017.

[32] A. Radford, J. Wu, R. Child, D. Luan, D. Amodei and I. Sutskever, "Language Models are
Unsupervised Multitask Learners," OpenAI technical report, 2019.

[33] R. T. Rockafellar and S. Uryasev, "Optimization of Conditional Value-at-Risk," Journal of Risk,
2(3):21-42, 2000.

[34] A. Dutta, S. Krishnan, N. Kwatra and R. Ramjee, "Accuracy is Not All You Need," NeurIPS, 2024.

[35] L. Fang et al., "What is Wrong with Perplexity for Long-context Language Modeling?,"
arXiv:2410.23771, 2024.

[36] S. M. M. Murshed, H. Bright, R. Karim and A. S. Sichani, "EdgeLLM-Nano: Auditing Polar-Guided
Key-Cache Compression and Consistency-Anchored Pruning on a 33.6 MB On-Device Language Model,"
arXiv:2610.14475, 2026.

[37] A. Chen, R. Geh, A. Grover, G. Van den Broeck and D. Israel, "The Pitfalls of KV Cache
Compression," ACL, 2026.

[38] Y. Feng, H. Guo, J. Lv, S. K. Zhou and X. Xie, "Taming the Fragility of KV Cache Eviction in LLM
Inference," arXiv:2510.13334, 2025.

[39] L. Haverbeck, C. Amo Alonso, A. F. Posada-Moreno, S. Trimpe and M. Pavone, "The risk of KV cache
compression," NeurIPS, 2026.

[40] L. Lu et al., "One Size Does Not Fit All: Token-Wise Adaptive Compression for KV Cache,"
arXiv:2603.04411, 2026.

[41] B. Lin et al., "MatryoshkaKV: Adaptive KV Compression via Trainable Orthogonal Projection,"
ICLR, 2025.

[42] G. Li, M. Rezagholizadeh, M. Yang, V. Appia and E. Barsoum, "X-EcoMLA: Upcycling Pre-Trained
Attention into MLA for Efficient and Extreme KV Compression," arXiv:2503.11132, 2025.

[43] Z. Wang, Z. Xie and T. Ji, "MLAfication: Efficiently Enabling High-Fidelity MLA for Modern
LLMs," arXiv:2610.17202, 2026.

[44] Y. Fu et al., "Not All Heads Matter: A Head-Level KV Cache Compression Method with Integrated
Retrieval and Reasoning," ICLR, 2025.

[45] J. Y. Yang et al., "No Token Left Behind: Reliable KV Cache Compression via Importance-Aware
Mixed Precision Quantization," arXiv:2402.18096, 2024.

[46] Y. Xu et al., "ThinK: Thinner Key Cache by Query-Driven Pruning," ICLR, 2025.

[47] C.-C. Chang et al., "xKV: Cross-Layer KV-Cache Compression via Aligned Singular Vector
Extraction," ICML, 2026.

[48] K. Staniszewski and A. Łańcucki, "KV Cache Transform Coding for Compact Storage in LLM
Inference," ICLR, 2026.

[49] A. Jaiswal et al., "Compressing LLMs: The Truth is Rarely Pure and Never Simple," ICLR, 2024.

[50] J. Yuan et al., "KV Cache Compression, But What Must We Give in Return? A Comprehensive
Benchmark of Long Context Capable Approaches," arXiv:2407.01527, 2024.

[51] C.-P. Hsieh et al., "RULER: What's the Real Context Size of Your Long-Context Language
Models?," COLM, 2024.

[52] Y. Feng et al., "CriticalKV: Optimizing KV Cache Eviction from an Output Perturbation
Perspective," ICML, 2026.

[53] T. Li, A. Beirami, M. Sanjabi and V. Smith, "Tilted Empirical Risk Minimization," ICLR, 2021.

[54] F. Zuo, Z. Zhou, H. Cong, X. Xi and H. F. Leung, "RateQuant: Optimal Mixed-Precision KV Cache
Quantization via Rate-Distortion Theory," arXiv:2605.06675, 2026.

[55] Y. Zhang et al., "SnapMLA: Efficient Long-Context MLA Decoding via Hardware-Aware FP8 Quantized
Pipelining," arXiv:2602.10718, 2026.

[56] DeepSeek-AI, "DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models,"
arXiv:2512.02556, 2025. FP8 latent-cache layout documented in `github.com/deepseek-ai/FlashMLA`.

[57] Z. Su et al., "QuantMLA: Function-Aligned Dual-Path Quantization for Low-Bit MLA KV Caching,"
arXiv:2609.36760, 2026.

[58] S. Ji et al., "RoLaQ: Joint Rotation and Range Calibration for 2-Bit KV Caches in Multi-Head
Latent Attention," arXiv:2610.20686, 2026.

[59] T. Chen et al., "RAQ-MLA: Role-Aware Quantization for Multi-Head Latent Attention Caches,"
arXiv:2610.33625, 2026.

[60] R. Krishnan and V. Schulz, "A JoLT for the KV cache: Near-Lossless KV Cache Compression via
Joint Rank-bit Allocation," arXiv:2607.12550, 2026.

[61] M. Nikolić, A. H. Zadeh, E. Torres Sanchez and A. Moshovos, "Displacement Is Not Direction:
Evaluating Fidelity Metrics for Quantized LLM Deployment," arXiv:2606.19558, 2026.

[62] B. Kang, S. Yun, H. Kim and H. Seo, "Risk-Controlled KV-Cache Eviction: From Memory Budgets to
Risk Targets," arXiv:2609.27981, 2026.

[63] A. Balashov and O. Ponomarova, "TriRoute: Unified Learned Routing for Joint Adaptive Attention,
Experts, and KV-Cache Allocation," arXiv:2607.06601, 2026.

[64] C. Ni et al., "NVFP4-MLA: Unified FP4 KV-Cache Storage and Attention Computation for Multi-Head
Latent Attention," arXiv:2611.18972, 2026.

[65] M. Kim, "Polynomial Context-Truncation Sensitivity in Autoregressive Language Models: Sequential
Wyner-Ziv Bounds for KV Cache Compression," arXiv:2605.25085, 2026.

[66] W. Gao, X. Zhou, P. Sun, T. Zhang and Y. Wen, "Rethinking Key-Value Cache Compression Techniques
for Large Language Model Serving," MLSys, 2025.

[67] J. Zhang and H. Chen, "BellowsKV: One Latent for Many Layers, Expanded on Demand,"
arXiv:2610.35023, 2026.

[68] S. Ha, J. Lee and Y.-S. Jeon, "KV-COBRA: KV Cache Compression via Co-Optimized Bit-Rank
Allocation," arXiv:2609.24298, 2026.

[69] Z. Teng et al., "SlimKV: Joint Token-Feature KV Cache Compression with Reconstruction-Free Beacon
Attention," arXiv:2610.02953, 2026.

## Appendix

## Router training and selection details

Layer 0 is kept at full width to avoid the circularity of compressing the state that decides the
compression. Deployment uses the hard choice $y_t=\text{onehot}(\arg\max a_t)$. Training passes
gradients through it with a straight-through estimator [28], $\hat y_t = y_t +
p_t-\operatorname{stopgrad}(p_t)$ with $p_t=\operatorname{softmax}(a_t/\tau)$, so that the forward
pass is exactly the deployed hard rollout, and minimizes

$$\mathcal J(\theta)=\mathcal L_{LM}(\hat y)+\lambda\frac{1}{Td_c}\sum_t\sum_{m}p_{t,m}\mathcal T_m$$

with the base model frozen. Isolated-token capacity labels, the obvious supervised target, are not
joint-rollout labels: an early router trained on them collapsed toward the smallest tier when every
token was compressed at once, and second-order interaction measurements confirm that isolated labels
are misaligned with joint truncation, although only locally (Appendix E).

The 4-tier grid is $\{16,64,160,256\}$ at 30M and $\{32,128,320,512\}$ at 250M (6.25%, 25%, 62.5% and
100% of $d_c$). The fine grid runs from 16 in steps of 16 up to 64 and in steps of 32 thereafter,
giving 14 tiers at 122M ($d_c=384$) and 18 at 250M ($d_c=512$). Candidate $\lambda$ values were
trained on 16 sequences, and $\lambda$ was chosen on four validation sequences as the cheapest
candidate within +0.15 nat of full MLA that also beat an exact-byte static control. The selected
values are $\lambda=0.4$ (30M), $0.8$ (122M), $0.4$ (250M, 4 tiers) and $0.8$ (250M, 18 tiers); the
two 250M policies were trained and frozen independently. The 122M and 250M-fine routers start from a
random initialization; the other two start from the isolated-position supervised router. At 122M the
4-tier grid produced no candidate that beat the exact-byte static control within the validation
budget, and the 14-tier grid was adopted before any fresh-window run; this is consistent with the
tier-resolution explanation of Appendix B,
but means the 30M-coarse / 122M-fine contrast was not designed in advance. Four older development
sequences were observed repeatedly during method development; they are exploratory and enter no
confirmatory claim.

On fresh sequences the 30M and 250M-coarse policies stay within the +0.15-nat selection budget
(+0.1001 and +0.1158 nat); the 122M and 250M-fine policies do not (+0.1823 and +0.1659, against
+0.1408 and +0.1483 on validation). Budget calibration and allocation quality are separate axes: 122M
misses its budget but keeps its advantage over random placement, while 250M-coarse meets its budget
and loses that advantage. A deployed system would need a larger calibration set, a risk margin, or
fallback to a higher tier.

**Figure 2.** (a) Mean required rate under the mean and maximum criteria, averaged over 768 probes
per scale. (b) Per-sequence router-minus-control loss differences at 30M and 122M; dots are
sequences, diamonds means, error bars paired sequence-bootstrap 95% intervals. (c) Mean fresh-sequence
loss increase over full MLA against cache bytes; both controls have exactly the router's
per-sequence bytes. Points are evaluated configurations, not an interpolated curve. Source:
`figures/elasticmla_main_results.pdf`.

## Confirmation protocol and provenance

**Storage and exact-byte controls.** The packed cache stores a flat values buffer, int32 offsets,
int16 ranks, an int16 channel permutation and the uncompressed RoPE key; layer 0 is always kept at full
width. For a batch-one sequence its exact tensor-payload byte count is

$$M_{\text{packed}}=
b\left[Td_c+(L-1)T\bar r+TLd_R\right]
+4L(T+1)+2LT+2Ld_c,$$

where $T$ is the sequence length, $L$ the number of layers, $b$ the element size in bytes ($b=4$
here), $\bar r=T^{-1}\sum_t r_t$, and the last three terms count offsets, ranks and permutations. The
only allocation-dependent term is $b(L-1)T\bar r$, so any two allocations with the same rate sum have
identical cache bytes, not approximately matched ones. The primary control spends the router's exact
per-sequence rate sum $S=qT+m$ by giving rate $q+1$ to $m$ random positions and $q$ to the rest,
averaged over 20 draws. Exact one-sided sign-flip $p$-values for the router against this control are
0.00065 (30M), 0.000049 (122M) and 0.0044 (250M, 18 tiers); simple causal rules based on position or
token type lose to the router at its bytes except at 250M with four tiers (Appendix C).

For 30M and 122M, commit `a4bcc7f` froze each policy file and its SHA-256 hash, the sampling seed
(91,827), 24 fresh sequences, 20 control permutations, the primary endpoint and the success rule,
before any fresh-window result existed (`notes/fresh_confirmation_protocol.md`). The
machine-readable manifest that later scripts authenticate against
(`experiments/fresh_confirmation_manifest.json`) was written afterwards, in the commit of the 30M/122M
results (`080af82`); it restates the frozen values, but the oracle and summary hashes it adds were not
part of the 30M/122M freeze. The 250M-coarse and 250M-fine entries were each committed to the manifest
before their runs (`1ee1528`, `010e670`).

The two departures from a clean pre-registration are these. First, the 250M-fine entry was added
after the 250M-coarse result was known, to test the tier-resolution explanation, and reused the same
24 windows (same seed and exclusion set). Its policy was trained and selected on the original
training and validation sequences only, so the reuse cannot have tuned it, but it is a second look at
windows whose coarse outcomes had been seen. Second, the original cloud commands preceded the later
manifest-enforcement arguments; the frozen protocol commit, complete logs and audits bind those
results, and future runs fail unless their manifest inputs match.

Fresh windows come from the held-out region and are separated from all 24 earlier oracle and
development windows, and from each other, by at least `block_size + 1` tokens.
`experiments/audit_fresh_confirmation.py` reconstructs the seeded sampler and recomputes every
statistic from the stored per-sequence rows; it checks sampling, byte equality and arithmetic, but
does not rerun the model. `experiments/audit_joint_training_replay.py` compared a separately
retrained policy with the frozen one and found a bit-for-bit match; the retrained files were not
committed, so repeating that check requires retraining. Exact one-sided sign-flip tests enumerate all
sign assignments, which assumes exchangeable signs under the null.

## Heuristic comparison details

The four rules are absolute position, token identity (a frequency-smoothed per-token lookup table),
inverse token frequency, and coarse token type, each fitted as a predictor of the router's own tier on
the 16 training sequences. Each rule scores tokens; in the main comparison (Section 6) a token gets
$r_t=\lfloor s_t+\beta\rfloor$ clipped to $[1,d_c]$, with $\beta$ solved per sequence and the integer
remainder given to the largest fractional parts, so that the rule spends exactly the router's rate sum
without being restricted to the router's tiers. In the second variant the rule receives the router's
realized tier multiset and only decides which positions get which tier (highest score, highest tier;
ties broken at random and averaged over five draws), the frame of the shuffle control. Every
evaluation asserts byte equality with the router.

**Table 9.** Router minus rule loss (nat) for every configuration and rule, with the rule choosing its own histogram (with 95% CI) or restricted to the router's tier multiset.

| Configuration | Rule | Router $-$ rule, own histogram | 95% CI | Router $-$ rule, router's histogram |
|---|---|---:|---|---:|
| 30M, 4 tiers | position | -0.0225 | [-0.0326, -0.0117] | -0.0804 |
| 30M, 4 tiers | token identity | +0.0024 | [-0.0079, +0.0130] | -0.0049 |
| 30M, 4 tiers | token frequency | -0.0084 | [-0.0162, +0.0002] | -0.0437 |
| 30M, 4 tiers | token type | -0.0146 | [-0.0241, -0.0050] | -0.0689 |
| 122M, 14 tiers | position | -0.0359 | [-0.0497, -0.0227] | -0.1309 |
| 122M, 14 tiers | token identity | -0.0033 | [-0.0133, +0.0065] | -0.0160 |
| 122M, 14 tiers | token frequency | -0.0045 | [-0.0175, +0.0091] | -0.0418 |
| 122M, 14 tiers | token type | -0.0284 | [-0.0421, -0.0151] | -0.1139 |
| 250M, 4 tiers | position | +0.0012 | [-0.0031, +0.0054] | -0.0210 |
| 250M, 4 tiers | token identity | +0.0045 | [+0.0012, +0.0080] | -0.0019 |
| 250M, 4 tiers | token frequency | +0.0071 | [+0.0028, +0.0114] | -0.0142 |
| 250M, 4 tiers | token type | +0.0009 | [-0.0035, +0.0053] | -0.0217 |
| 250M, 18 tiers | position | -0.0133 | [-0.0208, -0.0050] | -0.0397 |
| 250M, 18 tiers | token identity | +0.0022 | [-0.0053, +0.0100] | -0.0103 |
| 250M, 18 tiers | token frequency | -0.0001 | [-0.0084, +0.0090] | -0.0164 |
| 250M, 18 tiers | token type | -0.0114 | [-0.0189, -0.0039] | -0.0430 |

With its own histogram the router wins 6 of 16, ties 8 and loses 2. Restricted to the router's tier
multiset the rules lose 14 and tie 2 (30M token identity and 250M-coarse token identity), but that
variant handicaps them: the router chose its histogram together with its placement, and a
near-uniform histogram is itself better than a shuffled router histogram (Section 6). We therefore
treat the own-histogram comparison as the operative one. An earlier version of this comparison let
each rule run at its own validation-selected bytes, which differed from the router's by -6.5% to
+12.9% and decided almost every outcome by budget rather than placement; it is superseded by the
byte-matched results here (`notes/code_review_2026-10_corrections.md`).

The shuffle control of Section 6, which permutes the router's own tier multiset across positions,
loses to the router by 0.07989 nat (30M), 0.13907 (122M), 0.01765 (250M, 4 tiers) and 0.03551 (250M,
18 tiers), all with intervals excluding zero.

## Basis ablation details

With $W_{DKV}$, $W_{UK}$ and $W_{UV}$ bias-free, substituting $U^\top W_{DKV}$, $W_{UK}U$ and
$W_{UV}U$ for an orthonormal $U$ leaves the full-width function unchanged while making a prefix mask
a projection onto $\mathrm{span}(U_{:,:r})$; this is verified at full width to at most
$3.1\times10^{-5}$ logit deviation. The "grad" basis uses eigenvectors of
$\mathrm{sym}(\mathbb E[gc^\top])$, whose quadratic form is the mean first-order loss effect of
dropping a direction; its diagonal in the coordinate basis is the signed version of the saliency used
by the packed cache, so the deployed ordering is the axis-aligned special case of the same
criterion. The "model metric" basis uses principal directions of $A^{1/2}\mathbb E[cc^\top]A^{1/2}$
with $A=W_{UK}^\top W_{UK}+W_{UV}^\top W_{UV}$, the frame that minimizes reconstruction error in the
metric the model applies to the latent.

In our three models the worst-offset requirement under principal directions is 23.56%, 23.25% and
21.89% (paired falls 50.5, 49.7 and 49.9 points). Under the coordinate basis at 30M, 410 of 768
probes need at least 224 of 256 channels, against 3 under rotation; at 250M, 77 of 768 need the full
latent under coordinates and none under rotation. Ordering by first-order loss effect is
worse than ordering by reconstruction at every scale (10.7, 12.5 and 10.3 points): the worst-offset criterion binds near a quarter
of the width, far from where a linearization taken at full width applies. The model-metric frame wins
by under a point at 30M and 250M and ties principal directions at 122M, with about half of all
probes tied. Under rotated bases more probes have a nonmonotone rate-loss curve (59% to 82% at 30M, 78% to
98% at 250M), and rotated-basis mean-criterion values sit on the grid's smallest entry and are upper
bounds. The coordinate arm reproduces the main-text endpoints and histograms exactly. Table 10 gives
all four bases for DeepSeek-V2-Lite.

**Table 10.** DeepSeek-V2-Lite: mean suffix-safe rate as a fraction of $d_c$ in the four bases.

| $k$ (of 32) | coord | pca | grad | model metric |
|---:|---:|---:|---:|---:|
| 32 (mean) | 8.22% | 5.06% | 5.94% | 5.19% |
| 16 | 22.92% | 12.72% | 16.58% | 13.79% |
| 8 | 40.14% | 25.68% | 31.18% | 26.68% |
| 4 | 56.86% | 42.36% | 49.51% | 43.47% |
| 2 | 70.69% | 56.90% | 64.97% | 57.44% |
| 1 (max) | 78.65% | 67.34% | 73.47% | 67.58% |
| TCP | 0.704 | 0.623 | 0.675 | 0.624 |

These four bases were measured in two runs that share bit-identical evaluation tokens, probe
positions and baseline losses, checked before pairing; each run computed its own calibration
statistics, whose float16 GPU backward pass is not bit-deterministic.

The per-head KV control truncates the key and value of each head of an ordinary multi-head cache in
coordinate and rotated bases at loss budgets of 0.05-0.5 nat. The coordinate basis overstates the
required width by 1.65-3.22x on our three models but by 1.06-1.30x on GPT-2 and GPT-2-medium [32]
(`notes/kv_cache_basis_generalization.md`, `notes/low_rank_does_not_mean_compressible.md`).

## Pairwise interaction of truncations

Isolated-token labels would be joint-rollout labels if truncation effects were additive. We measured
the second-order mixed difference $L_{\{t_1,t_2\}}-L_{\{t_1\}}-L_{\{t_2\}}+L_{\emptyset}$, which
vanishes for any additive distortion, over 1008 position pairs per scale. It is nonzero, so isolated
labels are structurally misaligned with joint routing, but the misalignment is local. As a fraction
of the individual effects it is 9.09%, 12.17% and 13.17% at 30M, 122M and 250M for adjacent
positions averaged over three tested rates (16.79%, 23.28% and 22.78% at rate 16 alone), decays
monotonically with separation, and falls below 1.3% beyond 32 tokens. It grows with truncation
severity (5.69% at rate 16 to 1.07% at rate 224 at 30M, averaged over separations). We draw no scale
trend: the tested rates are fixed absolute values and so different fractions of $d_c$ at each scale,
and with 144 pairs per cell from eight sequences and no interval, the data neither establish nor
exclude growth with scale (`notes/pair_interaction_prediction5.md`).

## Packed-cache memory and latency

We benchmarked prefill followed by 128 incremental decode steps on a Tesla T4, comparing full-width
dense MLA, a uniform packed cache at the router's realized mean rate, and the router's packed cache.

**Table 11.** Prefill followed by 128 decode steps on a Tesla T4, router packed cache against full-width MLA. Cache bytes and decode times come from the paired append benchmark; peak memory from the later rerun with the harness fix described below.

| Model | Cache bytes, router / full | Peak allocated, router / full | Decode step, router (vs full) |
|---|---:|---:|---:|
| 30M | 67.4% | 99.7% | 18.83 ms (2.42x) |
| 122M | 59.6% | 99.3% | 42.11 ms (2.37x) |

Measured cache bytes track the byte formula of Appendix B. Peak allocated memory is essentially unchanged,
because at these model sizes and context lengths it is dominated by weights and the prefill's
vocabulary-sized logits, not by the cache. Decode is 2.4x slower per step. Most of the remaining cost
is the dense reconstruction of the latent before each attention call, which is inherent to a
persistent representation that is packed: removing it requires computing the per-head projections
directly on the ragged buffer, a kernel we have not written. We therefore claim byte-exact
persistent-cache savings, not peak-memory or throughput gains.

As first written, the packed decode step was 167.9x (30M) and 201.1x (122M) slower than full MLA.
Three unvectorized Python loops were responsible: `pack_latents`, `unpack_latents` and
`append_packed_latents` rebuilt the whole cached history token by token on every decode step, and
`forward_cached_packed` built its rank mask with a nested Python loop. Rewriting all three as
vectorized operations cut the regression to 3.00x and 2.96x, verified by 500 random-trial
cross-checks against the original implementations with zero mismatches. Reordering the flat buffer
(sequence, batch) made appending a concatenation, and moving per-step defensive validation to where
its guarantee is established removed the dominant remaining cost. This gives the 2.42x and 2.37x of
Table 11, measured as a paired benchmark against the previous version inside one T4 job (dense
control moved by 1.1% at 30M and 0.4% at 122M), and verified by bit-identical end-to-end decode logits, ranks and cache
bytes. An earlier version of the benchmark reported a 3.5-4.2% peak-memory reduction; it was a
harness artifact (only the router path released its prefill logits before decoding) and disappears
when every path does (`notes/measured_cache_memory_latency.md`). The 30M decode runs to position 320,
past its 256-token training context.

## Nonmonotone rate-loss curves and reproducibility

Raw rate-loss curves are frequently nonmonotone: 83.6%, 89.3% and 92.1% of mean-over-horizon curves
and 59.4%, 69.7% and 78.0% of max-over-horizon curves at 30M, 122M and 250M have at least one rise
(the grids have 10, 14 and 18 points, so these frequencies are not comparable across scales). This
is why $r^*$ uses the suffix rule. An earlier run at 250M stopped the rate grid at 384 and jumped to
512, which rounded every requirement in (384, 512] up to full width and overstated the 250M tail
rates by up to 4.3 points; all 250M numbers here come from the corrected rerun with the same seeds,
checkpoint, windows and channel orders. The 122M-minus-30M differences in the mean and max endpoints
are -0.781 points (95% CI [-1.617, +0.076]) and -1.156 points ([-3.849, +1.611]).

## Additional controls

**Bit width as the rate axis.** In a pre-registered probe on the same 768 probes per model, we quantized only the
probe token's latent, in every layer, at 1-6 and 8 bits (1 bit is the sign times the row's mean
magnitude) and took the smallest safe bit width $w^*$ under the suffix rule at $\epsilon=0.10$ nat. The
mean $w^*$ rises from 1.01 bits under the mean criterion to 2.85 (30M) and 2.78 (250M) at the worst
offset. These gaps, 1.84 and 1.77 bits, fall between our pre-registered thresholds for absent (at most
1 bit) and present (at least 2 bits), so the reading is inconclusive; the mean criterion sits at the
1-bit floor of the axis, so both gaps are lower bounds. Per-token quantization is far cheaper than
truncation under both criteria: at the worst offset about 3 of 16 bits (0.19 of the fp16 bytes)
suffice, where truncation keeps 0.72-0.74 of the coordinates.

**DeepSeek-V2-Lite nulls.** The equal-norm nulls on DeepSeek-V2-Lite are exploratory only. Our pre-registered check required the rerun
to reproduce the main-run per-probe rates on 99% of probes, and it reached 93.0% at $k=1$ because the
float16 saliency calibration with CPU offload is not deterministic, which changed the channel order
slightly (`experiments/public_mla/public_mla_null.json`). Paired comparisons within that run remain
valid, because truncation and the nulls share its channel order; they point the same way: at $k=1$
isotropic noise needs 0.103 less than truncation ([$-0.142$, $-0.066$]) and covariance-shaped noise
0.030 less ([$-0.056$, $-0.005$]).

**Probe mechanics.** The probe truncates a position inside a full-attention forward pass rather than
during decoding; a unit test (`tests/test_latent_quantization.py`) shows that this equals incremental
cached decoding with that token's latent masked. Probe positions in our models may include position 0 (3 of 768 at 250M); the
GPT-2 and DeepSeek-V2-Lite probes exclude it. Excluding offset 0 from the worst-offset criterion at
250M changes the rate from 0.718 to 0.700.

Code, unit tests, every result artifact and the dated lab notebook are available at
https://github.com/softkleenex/elasticmla; file paths in this paper refer to that repository. Every
result file records the SHA-256 of its checkpoint, data, policy and source, and every script refuses
to run when an input hash does not match the artifact that produced it.
