"""Held-out evaluation harness for Heuristic Driving vs Pretrained Deep RL.

Protocols:
1. CarRacing-v3 (raw 96x96x3 RGB pixels -> continuous [steer, gas, brake]):
   - 100 untouched test seeds: 1000..1099 (dev tuning used seeds 0..15 only)
   - Heuristic policy receives HUD-blacked-out frames (obs[84:] = 0)
   - Neural baseline: igpaub/ppo-CarRacing-v2 (25.11 MiB, 2,175,655 params, full 96x96x3 frame+HUD)
2. highway-fast-v0 (dense 3-lane multi-agent high-speed traffic):
   - 256 untouched test seeds: 70040000..70040255 (dev tuning used 0..31 and 100..227 only)
   - Neural baseline: manuelFabiano/highway-fast-v0 (1.15 MiB, 147,466 params DQN)
3. roundabout-v0 (unsignalized multi-lane urban roundabout):
   - 256 untouched test seeds: 70040000..70040255 (dev tuning used seeds 0..31 only)
   - Neural baseline: manuelFabiano/roundabout-v0 (1.15 MiB, 147,466 params DQN)
"""
import ast
import csv
import hashlib
import importlib.util
import json
import os
import time
import warnings

warnings.filterwarnings("ignore")

import gymnasium as gym
import highway_env  # noqa: F401
import numpy as np
from huggingface_hub import hf_hub_download
from stable_baselines3 import DQN, PPO


def load_zero_import_policy(path: str):
    raw = open(path, "rb").read()
    tree = ast.parse(raw)
    imports = [n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))]
    if imports:
        raise RuntimeError(f"Policy {path} contains forbidden import statements!")
    spec = importlib.util.spec_from_file_location("hl_policy", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.policy, len(raw), hashlib.sha256(raw).hexdigest()


def run_traffic_bench(env_id: str, policy_path: str, hf_repo: str, hf_file: str, out_csv: str):
    hl_policy, n_bytes, sha = load_zero_import_policy(policy_path)
    nn_path = hf_hub_download(hf_repo, hf_file)
    nn_bytes = os.path.getsize(nn_path)
    dqn = DQN.load(nn_path, device="cpu")
    nn_params = sum(p.numel() for p in dqn.policy.parameters())

    seeds = list(range(70_040_000, 70_040_256))
    env = gym.make(env_id)
    rows = []
    hl_lats, nn_lats = [], []
    t0 = time.perf_counter()

    for idx, s in enumerate(seeds):
        # 1. Heuristic code policy
        obs, _ = env.reset(seed=s)
        hl_ret, hl_steps, hl_crash, hl_spd_sum = 0.0, 0, 0, 0.0
        while True:
            ts = time.perf_counter()
            act = hl_policy(obs, hl_steps)
            hl_lats.append((time.perf_counter() - ts) * 1000.0)
            obs, r, term, trunc, info = env.step(int(act))
            hl_ret += float(r)
            hl_spd_sum += float(info.get("speed", 0.0))
            hl_steps += 1
            if term or trunc:
                hl_crash = 1 if info.get("crashed", False) else 0
                break

        # 2. Pretrained DQN neural policy from identical seed
        obs, _ = env.reset(seed=s)
        nn_ret, nn_steps, nn_crash, nn_spd_sum = 0.0, 0, 0, 0.0
        while True:
            ts = time.perf_counter()
            act, _ = dqn.predict(obs, deterministic=True)
            nn_lats.append((time.perf_counter() - ts) * 1000.0)
            obs, r, term, trunc, info = env.step(int(act))
            nn_ret += float(r)
            nn_spd_sum += float(info.get("speed", 0.0))
            nn_steps += 1
            if term or trunc:
                nn_crash = 1 if info.get("crashed", False) else 0
                break

        rows.append({
            "seed": s,
            "hl_return": round(hl_ret, 6),
            "nn_return": round(nn_ret, 6),
            "hl_crashed": hl_crash,
            "nn_crashed": nn_crash,
            "hl_mean_speed": round(hl_spd_sum / max(1, hl_steps), 4),
            "nn_mean_speed": round(nn_spd_sum / max(1, nn_steps), 4),
            "hl_steps": hl_steps,
            "nn_steps": nn_steps,
        })
        if (idx + 1) % 64 == 0:
            print(f"  [{env_id}] {idx+1}/256 done ({time.perf_counter()-t0:.1f}s)", flush=True)

    env.close()
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    hl_r = np.array([r["hl_return"] for r in rows])
    nn_r = np.array([r["nn_return"] for r in rows])
    diff = hl_r - nn_r
    summary = {
        "task": env_id,
        "n_episodes": len(seeds),
        "seed_range": [seeds[0], seeds[-1]],
        "hl_policy_path": policy_path,
        "hl_bytes": n_bytes,
        "hl_sha256": sha,
        "nn_repo": f"{hf_repo}/{hf_file}",
        "nn_bytes": nn_bytes,
        "nn_params": nn_params,
        "hl_mean": float(hl_r.mean()),
        "hl_se": float(hl_r.std(ddof=1) / np.sqrt(len(hl_r))),
        "nn_mean": float(nn_r.mean()),
        "nn_se": float(nn_r.std(ddof=1) / np.sqrt(len(nn_r))),
        "paired_diff_mean": float(diff.mean()),
        "paired_diff_se": float(diff.std(ddof=1) / np.sqrt(len(diff))),
        "hl_crash_rate": float(np.mean([r["hl_crashed"] for r in rows])),
        "nn_crash_rate": float(np.mean([r["nn_crashed"] for r in rows])),
        "hl_p95_ms": float(np.percentile(hl_lats[10:], 95)),
        "nn_p95_ms": float(np.percentile(nn_lats[10:], 95)),
    }
    print(
        f"DONE {env_id}: HL={summary['hl_mean']:.3f}±{summary['hl_se']:.3f} "
        f"(crash {100*summary['hl_crash_rate']:.1f}%, {n_bytes}B, {summary['hl_p95_ms']:.3f}ms) vs "
        f"DQN={summary['nn_mean']:.3f}±{summary['nn_se']:.3f} "
        f"(crash {100*summary['nn_crash_rate']:.1f}%, {nn_bytes/1024/1024:.2f}MiB, {summary['nn_p95_ms']:.3f}ms)",
        flush=True,
    )
    return summary


def run_carracing_bench(policy_path: str, hf_repo: str, hf_file: str, out_csv: str):
    hl_policy, n_bytes, sha = load_zero_import_policy(policy_path)
    nn_path = hf_hub_download(hf_repo, hf_file)
    nn_bytes = os.path.getsize(nn_path)
    ppo = PPO.load(nn_path, device="cpu")
    nn_params = sum(p.numel() for p in ppo.policy.parameters())

    seeds = list(range(1000, 1100))
    env = gym.make("CarRacing-v3", continuous=True)
    rows = []
    hl_lats, nn_lats = [], []
    t0 = time.perf_counter()

    for idx, s in enumerate(seeds):
        # 1. Heuristic code policy with bottom dashboard HUD blacked out (obs[84:] = 0)
        obs, _ = env.reset(seed=s)
        hl_ret, hl_steps = 0.0, 0
        while True:
            masked = obs.copy()
            masked[84:] = 0
            ts = time.perf_counter()
            act = hl_policy(masked, hl_steps)
            hl_lats.append((time.perf_counter() - ts) * 1000.0)
            obs, r, term, trunc, _ = env.step(np.asarray(act, dtype=np.float32))
            hl_ret += float(r)
            hl_steps += 1
            if term or trunc:
                break

        # 2. Pretrained CNN-PPO neural policy (full 96x96x3 RGB frame including HUD)
        obs, _ = env.reset(seed=s)
        nn_ret, nn_steps = 0.0, 0
        while True:
            chw = np.transpose(obs, (2, 0, 1))
            ts = time.perf_counter()
            act, _ = ppo.predict(chw, deterministic=True)
            nn_lats.append((time.perf_counter() - ts) * 1000.0)
            obs, r, term, trunc, _ = env.step(act)
            nn_ret += float(r)
            nn_steps += 1
            if term or trunc:
                break

        rows.append({
            "seed": s,
            "hl_return": round(hl_ret, 6),
            "nn_return": round(nn_ret, 6),
            "hl_solved_900": int(hl_ret >= 900.0),
            "nn_solved_900": int(nn_ret >= 900.0),
            "hl_steps": hl_steps,
            "nn_steps": nn_steps,
        })
        if (idx + 1) % 10 == 0:
            hl_so_far = np.mean([r["hl_return"] for r in rows])
            nn_so_far = np.mean([r["nn_return"] for r in rows])
            print(
                f"  [CarRacing-v3] {idx+1}/100 done ({time.perf_counter()-t0:.1f}s) "
                f"running HL={hl_so_far:.2f} vs CNN-PPO={nn_so_far:.2f}",
                flush=True,
            )

    env.close()
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    hl_r = np.array([r["hl_return"] for r in rows])
    nn_r = np.array([r["nn_return"] for r in rows])
    diff = hl_r - nn_r
    summary = {
        "task": "CarRacing-v3",
        "n_episodes": len(seeds),
        "seed_range": [seeds[0], seeds[-1]],
        "hud_masked_for_hl": True,
        "hl_policy_path": policy_path,
        "hl_bytes": n_bytes,
        "hl_sha256": sha,
        "nn_repo": f"{hf_repo}/{hf_file}",
        "nn_bytes": nn_bytes,
        "nn_params": nn_params,
        "world_models_published_mean": 906.0,
        "hl_mean": float(hl_r.mean()),
        "hl_se": float(hl_r.std(ddof=1) / np.sqrt(len(hl_r))),
        "hl_min": float(hl_r.min()),
        "hl_solved_rate": float((hl_r >= 900.0).mean()),
        "nn_mean": float(nn_r.mean()),
        "nn_se": float(nn_r.std(ddof=1) / np.sqrt(len(nn_r))),
        "nn_min": float(nn_r.min()),
        "nn_solved_rate": float((nn_r >= 900.0).mean()),
        "paired_diff_mean": float(diff.mean()),
        "paired_diff_se": float(diff.std(ddof=1) / np.sqrt(len(diff))),
        "hl_p95_ms": float(np.percentile(hl_lats[50:], 95)),
        "nn_p95_ms": float(np.percentile(nn_lats[50:], 95)),
    }
    print(
        f"DONE CarRacing-v3: HL={summary['hl_mean']:.2f}±{summary['hl_se']:.2f} "
        f"(min {summary['hl_min']:.1f}, {n_bytes}B, {summary['hl_p95_ms']:.3f}ms) vs "
        f"CNN-PPO={summary['nn_mean']:.2f}±{summary['nn_se']:.2f} "
        f"(min {summary['nn_min']:.1f}, {nn_bytes/1024/1024:.2f}MiB, {summary['nn_p95_ms']:.3f}ms)",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    summaries = []
    summaries.append(
        run_traffic_bench(
            "highway-fast-v0",
            "policies/highway.py",
            "manuelFabiano/highway-fast-v0",
            "dqn_highway_fast.zip",
            "results/highway256.csv",
        )
    )
    summaries.append(
        run_traffic_bench(
            "roundabout-v0",
            "policies/roundabout.py",
            "manuelFabiano/roundabout-v0",
            "dqn_roundabout.zip",
            "results/roundabout256.csv",
        )
    )
    summaries.append(
        run_carracing_bench(
            "policies/carracing.py",
            "igpaub/ppo-CarRacing-v2",
            "ppo-CarRacing-v2.zip",
            "results/carracing100.csv",
        )
    )
    with open("results/summary.json", "w") as f:
        json.dump(summaries, f, indent=2)
    print("ALL HELD-OUT BENCHMARKS COMPLETE -> results/summary.json")
