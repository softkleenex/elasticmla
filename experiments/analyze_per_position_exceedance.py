"""Per-position exceedance at matched bytes (pre-registered analysis R11).

Pre-registration: ``notes/2026-12-14_r11_per_position_plan.md`` (committed in 8a4b1d4
before this script existed). Arms, metrics and readings are fixed there; this module
only settles implementation details, which are recorded in the output JSON.

Every position of every one of the 24 Table 2 windows is scored under each arm against
the full fp32 model (the dense forward). Per position the loss change is
``loss_arm - loss_full``; per arm we report the share of positions whose change exceeds
epsilon in {0.05, 0.10}, the mean change, and 95% sequence-bootstrap intervals.

Arms (each applied to every token):

1. ``fp16``     the same model under fp16 autocast: the numerical floor.
2. ``int8``/``int4``  per-token absmax latent quantization exactly as R4
   (``analyze_latent_quantization.forward_quantized``; fp16 scale, RoPE key kept).
3. ``router``   the deployed contextual router policy (manifest policy file per
   configuration), packed cache, at its own per-sequence bytes.
4. ``random``   exact-byte random placement at the router's bytes (rank q+1 at m random
   positions, q elsewhere, S = qT + m the router's downstream rank sum), 20 draws, with the
   generator seed formula of ``confirm_fresh_contextual_router.py``.
5. ``lookup``   the frequency-smoothed per-token lookup table (token identity rule of
   Appendix C, fitted on the router's decisions on its 16 training sequences) placed at
   exactly the router's rank sum by ``evaluate_causal_heuristic_routers.match_total``.
6. ``uniform_coord``  every downstream token at round(router mean downstream rank) in the
   router's own saliency coordinate order; layer 0 full like the router. Bytes reported.
7. ``uniform_pca``    the same rank in principal directions of E[cc^T], calibrated on the
   Section 5.5 calibration windows (``analyze_basis_dependence``: latent_moments,
   build_bases, rotate_model), with the rotated model checked to be exact at full rank.

Paired per-sequence differences (sequence bootstrap): router - random, router - lookup,
int8 - router. Readings (a)-(c) are evaluated mechanically from the pre-specified rules.

Sanity checks (run first; the script stops if one fails): the int8/int4 arms must
reproduce the stored R4 fraction above epsilon and mean loss change on these windows; the
regenerated windows must match the reference records/summary; and, per configuration, the
router and lookup implementations must reproduce their stored mean losses on the first
fresh confirmation windows (a replay of already-reported numbers; nothing new is computed
or reported on the fresh windows).

Note: the Table 2 windows are the contextual oracle windows, i.e. the router's own
16 training, 4 validation and 4 exploratory test sequences, and the lookup table is
fitted on the 16 training ones. Router and lookup rows are therefore largely in-sample;
the output labels each window's split and lists the test-window values separately.

The optional eviction arm of the plan is not run.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from elastic_mla import ContextualElasticMLAGPT, MLAGPT  # noqa: E402

PREREGISTRATION = "notes/2026-12-14_r11_per_position_plan.md"
PREREGISTRATION_COMMIT = "8a4b1d4"
EPSILONS = (0.05, 0.10)
READING_EPSILON = 0.10
FP16_FLOOR_THRESHOLD = 0.005
BOOTSTRAP_SEED_BASE = 88_100
R4_FRACTION_TOLERANCE = 2e-3
R4_MEAN_TOLERANCE = 1e-4
FRESH_REPLAY_TOLERANCE = 5e-3
ROTATION_TOLERANCE = 2e-3


def load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


quant = load_module("latent_quantization", "analyze_latent_quantization.py")
null_module = quant.null_module
risk = quant.risk
basis = load_module("basis_dependence", "analyze_basis_dependence.py")
heuristic = load_module("causal_heuristic", "evaluate_causal_heuristic_routers.py")


# ----------------------------------------------------------------------------- metrics


def exceedance_by_sequence(delta: np.ndarray, epsilon: float) -> np.ndarray:
    """Share of positions above epsilon, per sequence. ``delta`` is (sequences, positions)."""
    return np.mean(np.asarray(delta) > epsilon, axis=1)


def sequence_bootstrap(per_sequence: np.ndarray, draws: int, seed: int) -> dict:
    """Mean over sequences with a percentile sequence-bootstrap 95% interval."""
    values = np.asarray(per_sequence, dtype=np.float64)
    ci = risk.sequence_cluster_bootstrap_mean_ci(
        {i: [float(v)] for i, v in enumerate(values)}, n_bootstrap=draws, seed=seed)
    return {"value": float(values.mean()), "sequence_bootstrap_95pct_ci": [float(c) for c in ci]}


def per_sequence_metrics(delta: np.ndarray, exceed: dict | None = None) -> dict:
    """Per-sequence shares above each epsilon and mean change.

    ``exceed`` optionally supplies precomputed per-position exceedance frequencies
    (the random arm averages indicators over draws); otherwise ``delta > epsilon``.
    """
    out = {"mean": np.asarray(delta, dtype=np.float64).mean(axis=1)}
    for eps in EPSILONS:
        out[eps] = (np.asarray(exceed[eps], dtype=np.float64).mean(axis=1) if exceed is not None
                    else exceedance_by_sequence(delta, eps))
    return out


def held_out_values(metrics: dict, indices: list[int]) -> dict:
    """Point values on a subset of windows (descriptive, no interval)."""
    out = {f"share_above_{eps:.2f}": float(np.mean(metrics[eps][indices])) for eps in EPSILONS}
    out["mean_loss_change_nats"] = float(np.mean(metrics["mean"][indices]))
    return out


def summarize_arm(metrics: dict, draws: int, seed: int, max_change: float) -> dict:
    return {
        **{f"share_above_{eps:.2f}": sequence_bootstrap(metrics[eps], draws, seed + i)
           for i, eps in enumerate(EPSILONS)},
        "mean_loss_change_nats": sequence_bootstrap(metrics["mean"], draws, seed + 9),
        "max_position_loss_change_nats": float(max_change),
    }


def paired_difference(first: dict, second: dict, draws: int, seed: int) -> dict:
    """first - second per sequence, for every metric, with sequence-bootstrap intervals."""
    out = {}
    for i, key in enumerate((*EPSILONS, "mean")):
        name = f"share_above_{key:.2f}" if key != "mean" else "mean_loss_change_nats"
        out[name] = sequence_bootstrap(np.asarray(first[key]) - np.asarray(second[key]),
                                       draws, seed + i)
    return out


def reading_a(fp16_share_above_010: float) -> dict:
    near = fp16_share_above_010 >= FP16_FLOOR_THRESHOLD
    return {
        "rule": "fp16 share above 0.10 nat >= 0.5% -> epsilon 0.10 near numerical floor; drop 0.05 rows",
        "fp16_share_above_0.10": float(fp16_share_above_010),
        "triggered": bool(near),
        "reading": ("epsilon = 0.10 is near the numerical floor; the 0.05 rows are dropped"
                    if near else
                    "fp16 floor puts fewer than 0.5% of positions above 0.10 nat; "
                    "epsilon = 0.10 sits above the numerical floor and all rows are kept"),
    }


def reading_c(int8_share: float, router_share: float, paired_ci: list) -> dict:
    extend = int8_share < router_share and paired_ci[1] < 0
    return {
        "rule": ("int8 share above 0.10 below the router's, with the paired int8 - router "
                 "interval excluding zero -> int8 dominance extends to the per-position metric"),
        "int8_share_above_0.10": float(int8_share),
        "router_share_above_0.10": float(router_share),
        "int8_minus_router_95pct_ci": [float(c) for c in paired_ci],
        "extended": bool(extend),
        "reading": ("int8 dominance extends to the per-position metric" if extend else
                    "int8 dominance statement restricted to mean loss"),
    }


# ------------------------------------------------------------------------------ arms


def exact_byte_random_ranks(ranks: torch.Tensor, seq_idx: int, repeat: int,
                            seed: int) -> torch.Tensor:
    """Section 6 control: q+1 at m random positions, q elsewhere, same rank sum.

    Same generator seed formula as ``confirm_fresh_contextual_router.py``; ``seq_idx``
    indexes the evaluation windows of this analysis.
    """
    flat_size = ranks.numel()
    q, remainder = divmod(int(ranks.sum()), flat_size)
    generator = torch.Generator().manual_seed(300_000_000 + seed * 10_000 + seq_idx * 100 + repeat)
    static = torch.full_like(ranks.cpu(), q)
    if remainder:
        static.view(-1)[torch.randperm(flat_size, generator=generator)[:remainder]] += 1
    return static


def fit_lookup_table(train_tokens: np.ndarray, train_ranks: np.ndarray):
    """Frequency-smoothed per-token mean router rank (Appendix C token identity rule).

    Same estimator as ``evaluate_causal_heuristic_routers.py``: (sum + 4 * global mean) /
    (count + 4), unseen tokens get the global mean.
    """
    global_mean = float(train_ranks.mean())
    sums: dict[int, float] = {}
    counts: dict[int, int] = {}
    for tok, rank in zip(train_tokens.ravel(), train_ranks.ravel()):
        tok = int(tok)
        sums[tok] = sums.get(tok, 0.0) + float(rank)
        counts[tok] = counts.get(tok, 0) + 1
    table = {t: (s + 4 * global_mean) / (counts[t] + 4) for t, s in sums.items()}

    def scores(tokens: np.ndarray) -> np.ndarray:
        return np.asarray([table.get(int(t), global_mean) for t in tokens], dtype=np.float64)

    return scores, global_mean


def downstream_ranks(base: MLAGPT, ranks: torch.Tensor) -> list[torch.Tensor]:
    """Full layer 0 and the given ranks on every downstream layer, like the router."""
    return [torch.full_like(ranks, base.d_c)] + [ranks for _ in range(base.n_layers - 1)]


def whole_cache_fraction(bits: int, d_c: int, d_rope: int) -> float:
    """Quantized latent + fp16 scale + fp16 RoPE key over a full fp16 MLA cache entry."""
    return (d_c * bits / 8 + 2 + 2 * d_rope) / (2 * (d_c + d_rope))


def calibration_starts(data, block_size: int, repeats: int, per_repeat: int) -> list:
    """The published calibration windows (Section 5.5), disjoint across repeats."""
    high = int((len(data) - block_size) * 0.55)
    used: list[int] = []
    by_repeat = []
    for repeat in range(repeats):
        rng = np.random.default_rng(risk.CALIBRATION_SEED_BASE + repeat)
        starts = risk.sample_starts(rng, 0, high, per_repeat, min_separation=block_size + 1,
                                    excluded=used)
        by_repeat.append(starts)
        used.extend(map(int, starts))
    return by_repeat


# ------------------------------------------------------------------------------ main


def config_files(router_dir: Path, config: str, manifest: dict) -> dict:
    suffix = "_fine" if config.endswith("_fine") else ""
    entry = manifest["scales"][config]
    return {
        "policy": router_dir / entry["policy_file"],
        "fresh_result": router_dir / f"fresh_confirmation{suffix}.json",
        "fresh_audit": router_dir / f"fresh_confirmation{suffix}_audit.json",
        "heuristic_result": router_dir / f"causal_heuristic_controls_router_bytes{suffix}.json",
        "oracle_summary": router_dir / "contextual_oracle_v1" / "contextual_oracle_v1_summary.json",
        "oracle_records": router_dir / "contextual_oracle_v1" / "contextual_oracle_v1_records.json",
        "split_source": router_dir / "router_max.pt",
    }


def authenticate_config(files: dict, entry: dict, hashes: dict) -> dict:
    """Refuse to run unless every router-side input matches its recorded hash."""
    got = {name: risk.file_sha256(path) for name, path in files.items()}
    if got["policy"] != entry["policy_sha256"]:
        raise SystemExit(f"policy hash {got['policy']} does not match the manifest")
    if got["oracle_summary"] != entry["contextual_summary_sha256"]:
        raise SystemExit("contextual oracle summary does not match the manifest")
    policy = torch.load(files["policy"], map_location="cpu", weights_only=False)
    if policy["checkpoint_sha256"] != hashes["checkpoint"] or policy["data_sha256"] != hashes["data"]:
        raise SystemExit("policy was not trained on this checkpoint/data")
    source = torch.load(files["split_source"], map_location="cpu", weights_only=False)
    if (source.get("oracle_summary_sha256") != got["oracle_summary"]
            or source.get("oracle_records_sha256") != got["oracle_records"]
            or source.get("split_sequences") != policy["split_sequences"]):
        raise SystemExit("split source does not authenticate the contextual oracle/policy split")
    fresh = json.loads(files["fresh_result"].read_text())
    audit = json.loads(files["fresh_audit"].read_text())
    if audit.get("status") != "passed" or audit.get("result_sha256") != got["fresh_result"]:
        raise SystemExit("fresh confirmation result lacks a matching passed audit")
    heur = json.loads(files["heuristic_result"].read_text())
    if (fresh["policy_sha256"] != got["policy"] or heur["policy_sha256"] != got["policy"]
            or heur["fresh_result_sha256"] != got["fresh_result"]
            or heur.get("placement") != "router-bytes"):
        raise SystemExit("stored fresh/heuristic results do not belong to this policy")
    return {"hashes": got, "policy": policy, "fresh": fresh, "heuristic": heur}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--reference-summary", type=Path, required=True,
                        help="published v5 spectrum summary (Table 2 windows, epsilon, calibration)")
    parser.add_argument("--reference-records", type=Path, default=None,
                        help="published v5 per-probe records; checks the regenerated windows")
    parser.add_argument("--quant-reference", type=Path, required=True,
                        help="stored R4 result for this scale (sanity check)")
    parser.add_argument("--router-dir", type=Path, required=True)
    parser.add_argument("--configs", nargs="+", required=True,
                        choices=("30m", "122m", "250m", "250m_fine"))
    parser.add_argument("--protocol-manifest", type=Path,
                        default=ROOT / "experiments" / "fresh_confirmation_manifest.json")
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), required=True)
    parser.add_argument("--bootstrap-draws", type=int, default=10_000)
    parser.add_argument("--fresh-replay-windows", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("MPS requested but unavailable")
    device = torch.device(args.device)
    torch.manual_seed(BOOTSTRAP_SEED_BASE)

    reference = json.loads(args.reference_summary.read_text())
    quant_ref = json.loads(args.quant_reference.read_text())
    manifest = json.loads(args.protocol_manifest.read_text())
    hashes = {"checkpoint": risk.file_sha256(args.checkpoint), "data": risk.file_sha256(args.data),
              "reference_summary": risk.file_sha256(args.reference_summary),
              "quant_reference": risk.file_sha256(args.quant_reference),
              "protocol_manifest": risk.file_sha256(args.protocol_manifest)}
    if hashes["checkpoint"] != reference["checkpoint_sha256"] or hashes["data"] != reference["data_sha256"]:
        raise SystemExit(f"checkpoint/data do not match the reference summary: {hashes}")
    q_inputs = quant_ref["inputs_sha256"]
    if (q_inputs["checkpoint"], q_inputs["data"], q_inputs["reference_summary"]) != (
            hashes["checkpoint"], hashes["data"], hashes["reference_summary"]):
        raise SystemExit("the R4 reference was not computed on these inputs")
    if args.reference_records is not None:
        hashes["reference_records"] = risk.file_sha256(args.reference_records)
    control_repeats, protocol_seed = int(manifest["control_repeats"]), int(manifest["seed"])

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    base = MLAGPT(**checkpoint["config"]).to(device).eval()
    base.load_state_dict(checkpoint["model"], strict=True)
    block_size, d_c = int(checkpoint["config"]["max_len"]), int(checkpoint["config"]["d_c"])
    d_rope, n_layers = int(checkpoint["config"]["d_rope"]), int(checkpoint["config"]["n_layers"])
    horizon, ref_epsilon = int(reference["future_horizon_exact"]), float(reference["epsilon_nats"])
    if ref_epsilon != READING_EPSILON:
        raise SystemExit("reference epsilon differs from the pre-registered 0.10")
    data = np.memmap(args.data, dtype=np.uint16, mode="r")
    starts, positions = null_module.evaluation_windows(
        data, block_size, horizon, int(reference["n_evaluation_sequences"]),
        int(reference["positions_per_sequence"]))
    starts = [int(s) for s in starts]
    if args.reference_records is not None:
        records = json.loads(args.reference_records.read_text())
        ours = [(starts[s], int(p)) for s in range(len(starts)) for p in positions[s]]
        if ours != [(int(r["sequence_start"]), int(r["pos"])) for r in records]:
            raise SystemExit("regenerated windows differ from the reference records")
    else:
        diagnostics = reference["mean_safe_rate_diagnostics_by_record"]
        if len(diagnostics) != sum(len(p) for p in positions):
            raise SystemExit("regenerated windows do not line up with the reference summary")
    tokens = risk.sequence_batch(data, starts, block_size)
    n_seq = len(starts)
    draws = args.bootstrap_draws

    def xy(s: int):
        return (torch.from_numpy(tokens[s:s + 1, :-1]).to(device),
                torch.from_numpy(tokens[s:s + 1, 1:]).to(device))

    def losses_of(forward) -> np.ndarray:
        out = np.empty((n_seq, block_size), dtype=np.float64)
        with torch.no_grad():
            for s in range(n_seq):
                x, y = xy(s)
                out[s] = risk.per_token_loss(forward(x, s).float(), y)[0]
        return out

    # Reference: full fp32 dense model.
    full = losses_of(lambda x, s: base(x)[0])
    deltas: dict[str, np.ndarray] = {}
    raw: dict[str, np.ndarray] = {"full_loss": full}

    # Arms 1-2 (configuration independent).
    def fp16_forward(x, s):
        with torch.autocast(device_type=device.type, dtype=torch.float16):
            return base(x)[0]
    deltas["fp16"] = losses_of(fp16_forward) - full
    for name, qmax in quant.QUANT_LEVELS.items():
        deltas[name] = losses_of(lambda x, s, q=qmax: quant.forward_quantized(base, x, q)) - full

    # Sanity check 1: R4 reproduction on the same windows.
    r4 = {}
    for name in quant.QUANT_LEVELS:
        stored = quant_ref["quantization"][name]
        ours_frac = float(np.mean(deltas[name] > ref_epsilon))
        ours_mean = float(deltas[name].mean())
        r4[name] = {
            "stored_fraction_above_0.10": stored["fraction_of_positions_above_epsilon"],
            "reproduced_fraction_above_0.10": ours_frac,
            "stored_mean_loss_change": stored["mean_loss_change_nats"]["mean"],
            "reproduced_mean_loss_change": ours_mean,
            "passed": bool(abs(ours_frac - stored["fraction_of_positions_above_epsilon"]) <= R4_FRACTION_TOLERANCE
                           and abs(ours_mean - stored["mean_loss_change_nats"]["mean"]) <= R4_MEAN_TOLERANCE),
        }
    print("R4 reproduction:", json.dumps(r4), flush=True)
    sanity = {"r4_reproduction": r4, "r4_tolerances": {"fraction": R4_FRACTION_TOLERANCE,
                                                       "mean": R4_MEAN_TOLERANCE}}
    if not all(v["passed"] for v in r4.values()):
        failure = {"status": "failed_sanity_check", "sanity_checks": sanity, "inputs_sha256": hashes}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(failure, indent=2) + "\n")
        raise SystemExit("R4 reproduction failed; stopping")

    # Principal-direction basis on the Section 5.5 calibration windows (config independent).
    cal = calibration_starts(data, block_size, int(reference["calibration_repeats"]),
                             int(reference["n_calibration_sequences_per_repeat"]))
    cc, gc, saliency = basis.latent_moments(base, data, cal, block_size=block_size,
                                            batch_size=1, device=device)
    forward_t, inverse_t, _ = basis.build_bases(cc, gc, saliency)
    rotated = basis.rotate_model(base, forward_t["pca"], inverse_t["pca"], device)
    deviation, exact = basis.check_rotation_is_exact(
        base, rotated, torch.from_numpy(tokens[:2, :-1].copy()).to(device), ROTATION_TOLERANCE)
    sanity["pca_rotation_full_rank_max_abs_logit_deviation"] = deviation
    if not exact:
        raise SystemExit(f"PCA rotation is not exact at full rank ({deviation:.3e})")
    identity_orders = [torch.arange(d_c, device=device) for _ in range(n_layers)]
    del cc, gc

    fixed_dense_bytes = block_size * n_layers * (d_c + d_rope) * 4
    configs_out = {}
    for c_idx, config in enumerate(args.configs):
        files = config_files(args.router_dir, config, manifest)
        auth = authenticate_config(files, manifest["scales"][config], hashes)
        policy, fresh, heur = auth["policy"], auth["fresh"], auth["heuristic"]
        if policy["channel_orders"] != reference["layer_channel_orders"]:
            raise SystemExit("policy channel orders differ from the reference summary orders")
        orders = [torch.tensor(o, device=device) for o in policy["channel_orders"]]
        model = ContextualElasticMLAGPT(base, [torch.tensor(o) for o in policy["channel_orders"]],
                                        policy["tiers"]).to(device).eval()
        model.router.load_state_dict(policy["router"])

        # Window split labels from the contextual oracle (the Table 2 windows are its windows).
        oracle_records = json.loads(files["oracle_records"].read_text())
        start_of = {int(r["seq"]): int(r["sequence_start"]) for r in oracle_records}
        split_of_start = {start_of[int(q)]: name for name, seqs in policy["split_sequences"].items()
                          for q in seqs}
        splits = [split_of_start.get(s, "none") for s in starts]

        # Lookup table fitted on the router's decisions on its 16 training sequences.
        train_tokens, train_ranks = [], []
        with torch.no_grad():
            for q in policy["split_sequences"]["train"]:
                st = start_of[int(q)]
                arr = np.asarray(data[st:st + block_size + 1], dtype=np.int64)
                x = torch.from_numpy(arr[:-1].copy())[None].to(device)
                _, _, ranks, _ = model.forward_cached_packed(x)
                train_tokens.append(arr[:-1])
                train_ranks.append(ranks.cpu().numpy().reshape(-1))
        lookup_scores, lookup_global = fit_lookup_table(np.stack(train_tokens), np.stack(train_ranks))

        def lookup_forward(x, arr_tokens, router_ranks):
            placed = heuristic.match_total(lookup_scores(arr_tokens), int(router_ranks.sum()), d_c)
            placed = torch.from_numpy(placed).view_as(router_ranks).to(device)
            return base.forward_cached_packed(x, ranks=downstream_ranks(base, placed),
                                              channel_orders=orders)

        # Sanity check 2: replay stored router and lookup losses on fresh windows.
        replay = []
        stored_lookup = {int(r["start"]): r for r in heur["fresh"]["lexical_identity"]["rows"]}
        with torch.no_grad():
            for row in fresh["rows"][:args.fresh_replay_windows]:
                st = int(row["start"])
                arr = np.asarray(data[st:st + block_size + 1], dtype=np.int64)
                x = torch.from_numpy(arr[:-1].copy())[None].to(device)
                y = torch.from_numpy(arr[1:].copy())[None].to(device)
                logits, caches, ranks, _ = model.forward_cached_packed(x)
                router_loss = float(risk.per_token_loss(logits, y).mean())
                logits, _ = lookup_forward(x, arr[:-1], ranks)
                lookup_loss = float(risk.per_token_loss(logits, y).mean())
                replay.append({"start": st, "stored_router_loss": row["router_loss"],
                               "router_loss": router_loss,
                               "stored_lookup_loss": stored_lookup[st]["loss"],
                               "lookup_loss": lookup_loss})
        replay_ok = all(abs(r["router_loss"] - r["stored_router_loss"]) <= FRESH_REPLAY_TOLERANCE
                        and abs(r["lookup_loss"] - r["stored_lookup_loss"]) <= FRESH_REPLAY_TOLERANCE
                        for r in replay)
        print(config, "fresh replay:", json.dumps(replay), flush=True)
        if not replay_ok:
            raise SystemExit(f"{config}: router/lookup do not reproduce stored fresh-window losses")

        # Arms 3-5 at exact bytes.
        router_d = np.empty((n_seq, block_size))
        lookup_d = np.empty((n_seq, block_size))
        random_mean = np.zeros((n_seq, block_size))
        random_exceed = {eps: np.zeros((n_seq, block_size)) for eps in EPSILONS}
        random_draw_max = -np.inf
        router_bytes, router_rate, packed_floor = [], [], []
        with torch.no_grad():
            for s in range(n_seq):
                x, y = xy(s)
                logits, caches, ranks, _ = model.forward_cached_packed(x)
                router_d[s] = risk.per_token_loss(logits, y)[0] - full[s]
                r_bytes = model.packed_cache_num_bytes(caches)
                router_bytes.append(r_bytes)
                router_rate.append(float(ranks.float().mean()))
                logits, caches = lookup_forward(x, tokens[s, :-1], ranks)
                if base.packed_cache_num_bytes(caches) != r_bytes:
                    raise AssertionError("lookup must match router bytes exactly")
                lookup_d[s] = risk.per_token_loss(logits, y)[0] - full[s]
                for repeat in range(control_repeats):
                    static = exact_byte_random_ranks(ranks, s, repeat, protocol_seed).to(device)
                    logits, caches = base.forward_cached_packed(
                        x, ranks=downstream_ranks(base, static), channel_orders=orders)
                    if base.packed_cache_num_bytes(caches) != r_bytes:
                        raise AssertionError("random placement must match router bytes exactly")
                    d = risk.per_token_loss(logits, y)[0] - full[s]
                    random_mean[s] += d / control_repeats
                    random_draw_max = max(random_draw_max, float(d.max()))
                    for eps in EPSILONS:
                        random_exceed[eps][s] += (d > eps) / control_repeats
                if c_idx == 0:
                    logits, _ = base.forward_cached_packed(
                        x, ranks=torch.full_like(ranks, d_c), channel_orders=orders)
                    packed_floor.append(float(np.abs(risk.per_token_loss(logits, y)[0] - full[s]).max()))
        mean_rate = float(np.mean(router_rate))
        uniform_rank = int(round(mean_rate))

        # Arms 6-7: uniform truncation at the router's mean downstream rate.
        def uniform(net, order_list):
            out, nbytes = np.empty((n_seq, block_size)), []
            with torch.no_grad():
                for s in range(n_seq):
                    x, y = xy(s)
                    r = torch.full(x.shape, uniform_rank, dtype=torch.long, device=device)
                    logits, caches = net.forward_cached_packed(
                        x, ranks=downstream_ranks(net, r), channel_orders=order_list)
                    out[s] = risk.per_token_loss(logits, y)[0] - full[s]
                    nbytes.append(net.packed_cache_num_bytes(caches))
            return out, nbytes
        coord_d, coord_bytes = uniform(base, orders)
        pca_d, pca_bytes = uniform(rotated, identity_orders)

        seed0 = BOOTSTRAP_SEED_BASE + 1000 * (c_idx + 1)
        metrics = {
            "router": per_sequence_metrics(router_d),
            "random": per_sequence_metrics(random_mean, random_exceed),
            "lookup": per_sequence_metrics(lookup_d),
            "uniform_coord": per_sequence_metrics(coord_d),
            "uniform_pca": per_sequence_metrics(pca_d),
            "int8": per_sequence_metrics(deltas["int8"]),
        }
        maxima = {"router": router_d.max(), "random": random_draw_max, "lookup": lookup_d.max(),
                  "uniform_coord": coord_d.max(), "uniform_pca": pca_d.max()}
        mean_router_bytes = float(np.mean(router_bytes))
        byte_info = {
            "router": {"bytes_exact_per_sequence": router_bytes, "match": "own"},
            "random": {"bytes_exact_per_sequence": router_bytes, "match": "exact per sequence (asserted)"},
            "lookup": {"bytes_exact_per_sequence": router_bytes, "match": "exact per sequence (asserted)"},
            "uniform_coord": {"bytes_per_sequence": coord_bytes, "match": "reported, not matched"},
            "uniform_pca": {"bytes_per_sequence": pca_bytes, "match": "reported, not matched"},
        }
        arms = {}
        for a_idx, name in enumerate(maxima):
            nbytes = float(np.mean(byte_info[name].get("bytes_exact_per_sequence",
                                                        byte_info[name].get("bytes_per_sequence"))))
            arms[name] = {
                **summarize_arm(metrics[name], draws, seed0 + 20 * a_idx, maxima[name]),
                "mean_packed_bytes": nbytes,
                "fraction_of_fixed_dense_mla_bytes": nbytes / fixed_dense_bytes,
                "byte_matching": byte_info[name]["match"],
            }
        arms["random"]["draws"] = control_repeats
        arms["random"]["note"] = ("shares are per-position exceedance frequencies averaged over "
                                  "draws; mean change averaged over draws; max over all draws")
        arms["uniform_coord"]["rank"] = arms["uniform_pca"]["rank"] = uniform_rank
        paired = {
            "router_minus_random": paired_difference(metrics["router"], metrics["random"], draws, seed0 + 500),
            "router_minus_lookup": paired_difference(metrics["router"], metrics["lookup"], draws, seed0 + 520),
            "int8_minus_router": paired_difference(metrics["int8"], metrics["router"], draws, seed0 + 540),
        }
        test_idx = [i for i, sp in enumerate(splits) if sp == "test"]
        held_out = {name: held_out_values(m, test_idx) for name, m in metrics.items()} if test_idx else None
        c_key = f"share_above_{READING_EPSILON:.2f}"
        configs_out[config] = {
            "policy_file": files["policy"].name,
            "tiers": policy["tiers"],
            "inputs_sha256": auth["hashes"],
            "router_mean_downstream_rate": mean_rate,
            "uniform_rank": uniform_rank,
            "fixed_dense_mla_bytes": fixed_dense_bytes,
            "lookup_global_mean_rank": lookup_global,
            "window_splits": splits,
            "fresh_window_replay": {"windows": replay, "tolerance_nats": FRESH_REPLAY_TOLERANCE,
                                    "passed": replay_ok,
                                    "scope": "replay of stored mean losses only; nothing reported on fresh windows"},
            "arms": arms,
            "paired_differences": paired,
            "reading_c": reading_c(float(metrics["int8"][READING_EPSILON].mean()),
                                   float(metrics["router"][READING_EPSILON].mean()),
                                   paired["int8_minus_router"][c_key]["sequence_bootstrap_95pct_ci"]),
            "held_out_test_windows_descriptive": {"n_windows": len(test_idx), "values": held_out},
        }
        for name, arr in (("router", router_d), ("lookup", lookup_d), ("random_mean", random_mean),
                          ("uniform_coord", coord_d), ("uniform_pca", pca_d)):
            raw[f"{config}__{name}"] = arr
        for eps in EPSILONS:
            raw[f"{config}__random_exceed_{eps:.2f}"] = random_exceed[eps]
        if c_idx == 0:
            sanity["packed_full_rank_vs_dense_max_abs_loss_difference"] = float(max(packed_floor))
        print(config, json.dumps({k: {m: v[m] for m in v if m.startswith("share") or m.startswith("mean_")}
                                  for k, v in arms.items()}), flush=True)

    shared = {}
    for a_idx, name in enumerate(("fp16", "int8", "int4")):
        shared[name] = summarize_arm(per_sequence_metrics(deltas[name]), draws,
                                     BOOTSTRAP_SEED_BASE + 20 * a_idx, deltas[name].max())
        raw[name] = deltas[name]
    shared["fp16"]["bytes"] = "no compression (numerical floor: autocast fp16 vs fp32)"
    for name, bits in (("int8", 8), ("int4", 4)):
        shared[name]["latent_bytes_fraction_of_fp16"] = bits / 16 + 1.0 / d_c
        shared[name]["whole_cache_fraction_of_fp16_mla"] = whole_cache_fraction(bits, d_c, d_rope)

    output = {
        "status": "complete",
        "analysis": "R11 per-position exceedance at matched bytes (pre-registered)",
        "preregistration": {"note": PREREGISTRATION, "commit": PREREGISTRATION_COMMIT},
        "device": str(device),
        "torch_version": torch.__version__,
        "inputs_sha256": {**hashes, "analysis_source": risk.file_sha256(Path(__file__)),
                          "latent_quantization_source": risk.file_sha256(ROOT / "experiments/analyze_latent_quantization.py"),
                          "basis_dependence_source": risk.file_sha256(ROOT / "experiments/analyze_basis_dependence.py"),
                          "causal_heuristic_source": risk.file_sha256(ROOT / "experiments/evaluate_causal_heuristic_routers.py")},
        "seeds": {"random_placement": f"300000000 + {protocol_seed} * 10000 + window * 100 + draw",
                  "bootstrap_base": BOOTSTRAP_SEED_BASE,
                  "calibration": f"{risk.CALIBRATION_SEED_BASE} + repeat",
                  "evaluation_windows": risk.EVALUATION_SEED},
        "epsilons_nats": list(EPSILONS),
        "bootstrap_draws": draws,
        "n_windows": n_seq, "positions_per_window": block_size, "n_positions": n_seq * block_size,
        "window_starts": starts,
        "d_c": d_c, "d_rope": d_rope, "n_layers": n_layers,
        "byte_conventions": {
            "packed": "model.packed_cache_num_bytes (fp32 values + offsets + ranks + RoPE key); "
                      "fraction is of a fixed dense fp32 MLA cache T * L * (d_c + d_rope) * 4",
            "quantized": "latent: bits/16 + 1/d_c of an fp16 latent; whole cache: quantized latent "
                         "+ fp16 scale + fp16 RoPE key over an fp16 MLA entry",
        },
        "implementation_details": [
            "reference is the dense fp32 forward base(x); int8/int4 use the R4 hook forward, "
            "which is the same dense computation",
            "router, random, lookup and uniform arms run through the packed cache path; layer 0 "
            "is full width in all of them, like the router",
            "uniform rank = round(router mean downstream rank over the 24 windows), per configuration",
            "PCA basis: eigenvectors of uncentred E[cc^T] on the 3 x 16 Section 5.5 calibration windows",
            "reading (c) uses epsilon = 0.10 (the paper's epsilon); 0.05 paired differences are descriptive",
            "optional eviction arm not run",
        ],
        "sanity_checks": sanity,
        "shared_arms": shared,
        "configurations": configs_out,
        "readings": {
            "a": reading_a(shared["fp16"][f"share_above_{READING_EPSILON:.2f}"]["value"]),
            "b": "router vs random and vs lookup are descriptive only; the confirmatory Section 6 "
                 "router result is unchanged whatever they show",
            "c": {config: v["reading_c"] for config, v in configs_out.items()},
        },
        "eviction_arm": "not run (optional, exploratory)",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    raw_path = args.output.with_suffix(".raw.npz")
    np.savez_compressed(raw_path, **{k: v.astype(np.float32) for k, v in raw.items()},
                        window_starts=np.asarray(starts))
    output["raw_npz_sha256"] = risk.file_sha256(raw_path)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output["readings"], indent=2))


if __name__ == "__main__":
    main()
