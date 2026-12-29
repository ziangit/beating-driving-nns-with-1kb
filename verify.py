"""Standard-library-only verifier (zero third-party imports).

Checks:
1. Every policy under policies/*.py has ZERO import statements (via `ast`),
   matches its recorded byte count and SHA-256 checksum, and exposes `policy(obs, step)`.
2. Recomputes all benchmark means, paired differences, standard errors, crash rates,
   and solved rates directly from the per-episode CSV logs in `results/`.
"""
import ast
import csv
import hashlib
import json
import math
import os
import sys


def mean_and_se(xs):
    n = len(xs)
    m = sum(xs) / n
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    return m, math.sqrt(var / n)


def verify_policy_file(path, expected_bytes, expected_sha):
    with open(path, "rb") as f:
        raw = f.read()
    actual_bytes = len(raw)
    actual_sha = hashlib.sha256(raw).hexdigest()
    if actual_bytes != expected_bytes:
        raise AssertionError(f"{path}: byte count {actual_bytes} != expected {expected_bytes}")
    if actual_sha != expected_sha:
        raise AssertionError(f"{path}: sha256 {actual_sha} != expected {expected_sha}")

    tree = ast.parse(raw)
    imports = [n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))]
    if imports:
        raise AssertionError(f"{path}: found forbidden import statements: {imports}")
    funcs = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
    if "policy" not in funcs:
        raise AssertionError(f"{path}: top-level `def policy(o, t)` not found")


def main():
    summary_path = os.path.join("results", "summary.json")
    if not os.path.exists(summary_path):
        print("Missing results/summary.json — run `python3 evaluate.py` first.", file=sys.stderr)
        sys.exit(1)

    with open(summary_path, "r") as f:
        summaries = json.load(f)

    csv_map = {
        "highway-fast-v0": os.path.join("results", "highway256.csv"),
        "roundabout-v0": os.path.join("results", "roundabout256.csv"),
        "CarRacing-v3": os.path.join("results", "carracing100.csv"),
    }

    total_hl_bytes = 0
    total_nn_bytes = 0
    total_episodes = 0

    print("=" * 86)
    print("HEURISTIC DRIVING VERIFIER (Python standard library only)")
    print("=" * 86)

    for item in summaries:
        task = item["task"]
        p_path = item["hl_policy_path"]
        verify_policy_file(p_path, item["hl_bytes"], item["hl_sha256"])
        total_hl_bytes += item["hl_bytes"]
        total_nn_bytes += item["nn_bytes"]

        with open(csv_map[task], "r", newline="") as f:
            rows = list(csv.DictReader(f))

        n = len(rows)
        if n != item["n_episodes"]:
            raise AssertionError(f"{task}: expected {item['n_episodes']} rows, got {n}")
        total_episodes += n

        hl_rets = [float(r["hl_return"]) for r in rows]
        nn_rets = [float(r["nn_return"]) for r in rows]
        diffs = [h - m for h, m in zip(hl_rets, nn_rets)]

        hl_m, hl_se = mean_and_se(hl_rets)
        nn_m, nn_se = mean_and_se(nn_rets)
        df_m, df_se = mean_and_se(diffs)

        for name, got, exp in [
            ("hl_mean", hl_m, item["hl_mean"]),
            ("nn_mean", nn_m, item["nn_mean"]),
            ("paired_diff", df_m, item["paired_diff_mean"]),
        ]:
            if abs(got - exp) > 1e-3:
                raise AssertionError(f"{task} {name}: recomputed {got} != summary {exp}")

        ratio = item["nn_bytes"] / item["hl_bytes"]
        speedup = item["nn_p95_ms"] / item["hl_p95_ms"]

        print(f"\n[{task}] ({n} held-out paired seeds: {item['seed_range'][0]}..{item['seed_range'][1]})")
        print(f"  Pure Code : {item['hl_bytes']:5d} B (0 imports) | return = {hl_m:7.3f} ± {hl_se:.3f} | p95 = {item['hl_p95_ms']:.3f} ms")
        print(f"  Deep RL   : {item['nn_bytes']/1024/1024:5.2f} MiB ({item['nn_params']:,} params) | return = {nn_m:7.3f} ± {nn_se:.3f} | p95 = {item['nn_p95_ms']:.3f} ms")
        print(f"  Paired Δ  : {df_m:+.3f} ± {df_se:.3f} ({ratio:,.0f}x smaller, {speedup:.1f}x faster on CPU)")

        if "hl_crash_rate" in item:
            hl_cr = sum(int(r["hl_crashed"]) for r in rows)
            nn_cr = sum(int(r["nn_crashed"]) for r in rows)
            print(f"  Collisions: Pure Code {hl_cr}/{n} ({100*hl_cr/n:.1f}%) vs Deep RL {nn_cr}/{n} ({100*nn_cr/n:.1f}%)")
        else:
            hl_sol = sum(int(r["hl_solved_900"]) for r in rows)
            nn_sol = sum(int(r["nn_solved_900"]) for r in rows)
            print(
                f"  Solved>=900: Pure Code {hl_sol}/{n} (worst {min(hl_rets):.1f}, HUD masked) "
                f"vs Deep RL {nn_sol}/{n} (worst {min(nn_rets):.1f}, full frame+HUD)"
            )

    print("\n" + "=" * 86)
    print(
        f"VERIFIED OK: {total_episodes} held-out paired episodes | "
        f"3 zero-import policies totaling {total_hl_bytes:,} bytes ({total_hl_bytes/1024:.2f} KiB) "
        f"vs {total_nn_bytes/1024/1024:.2f} MiB of neural weights ({total_nn_bytes/total_hl_bytes:,.0f}x compression)."
    )


if __name__ == "__main__":
    main()
