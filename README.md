# Beating Autonomous Driving Neural Nets with `< 1 KB` of Zero-Import Pure Python

Inspired by Jiayi Weng's ([`@Trinkle23897`](https://x.com/Trinkle23897)) [***Beating Neural Nets with Code***](https://trinkle23897.github.io/beating-neural-nets/) and his discussion on whether AI-crafted heuristics can rival learned neural policies in autonomous driving.

Every policy in [`policies/`](policies/) is **under `1,000` bytes** of standalone Python with **zero `import` statements**, **zero external weights**, and a uniform `action = policy(obs, step)` interface. Across **612 untouched held-out paired seeds** (1,224 rollouts), `2,992` total bytes (`2.92 KiB`) of pure Python outperform **`27.41 MiB`** (`2,470,587` parameters) of pretrained HuggingFace Deep RL models (`CNN-PPO` and `DQN`) on every task — achieving higher returns, `1.9×–3.3×` fewer collisions, and `9,606×` model compression.

![Held-Out Benchmark Summary](figures/results.png)

---

## Held-Out Benchmark Results

| Environment | Pure-Python Heuristic (`0` imports) | Pretrained Deep RL Baseline | Unseen Held-Out Protocol | Pure Python | Deep RL | Compression & Safety Delta |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`CarRacing-v3`**<br>*(raw `96×96×3` RGB pixels → continuous `[steer, gas, brake]`)* | [`policies/carracing.py`](policies/carracing.py)<br>**`996 B`** · **HUD blacked out** (`obs[84:] = 0`) | [`igpaub/ppo-CarRacing-v2`](https://huggingface.co/igpaub/ppo-CarRacing-v2)<br>**`25.11 MiB`** (`2,175,655` CNN-PPO params, full frame + HUD) | **100 tracks**<br>(`seeds 1000..1099`) | **`895.78 ± 5.24`**<br>*(min `512.7`, `0.060 ms`)* | `834.49 ± 17.43`<br>*(min `166.9`, `0.584 ms`)* | **`+61.29` pts** · **`26,433×` smaller** · **`9.7×` faster** |
| **`highway-fast-v0`**<br>*(dense 3-lane high-speed overtaking)* | [`policies/highway.py`](policies/highway.py)<br>**`998 B`** | [`manuelFabiano/highway-fast-v0`](https://huggingface.co/manuelFabiano/highway-fast-v0)<br>**`1.15 MiB`** (`147,466` DQN params) | **256 episodes**<br>(`seeds 70040000..70040255`) | **`26.672 ± 0.317`**<br>*(**`8.2%` crash**)* | `25.845 ± 0.409`<br>*(**`15.6%` crash**)* | **`+0.828` return** · **`1.9×` fewer crashes** · **`1,210×` smaller** |
| **`roundabout-v0`**<br>*(unsignalized multi-lane urban roundabout)* | [`policies/roundabout.py`](policies/roundabout.py)<br>**`998 B`** | [`manuelFabiano/roundabout-v0`](https://huggingface.co/manuelFabiano/roundabout-v0)<br>**`1.15 MiB`** (`147,466` DQN params) | **256 episodes**<br>(`seeds 70040000..70040255`) | **`10.061 ± 0.039`**<br>*(**`2.3%` crash**, `0.084 ms`)* | `9.346 ± 0.055`<br>*(**`7.8%` crash**, `0.142 ms`)* | **`+0.715` return (`>10 SE`)** · **`3.3×` fewer crashes** · **`1,210×` smaller** |

> **Fairness & Anti-Cheating Invariants**
> 1. **Zero HUD cheating on `CarRacing-v3`**: Before calling `policies/carracing.py`, the harness zeroes out the bottom dashboard (`obs[84:] = 0`), removing the true-speed bar, steering/gyro bars, and ABS sensors completely. Meanwhile, the `2.18M`-parameter CNN-PPO baseline receives the full unmasked `96×96×3` image including the HUD.
> 2. **Strict dev / held-out split**: Iterative Heuristic Learning inspected failure traces strictly on small dev splits (`0..15` for `CarRacing-v3`; `0..31` and `100..227` for traffic). All reported metrics come from untouched held-out seeds (`1000..1099` and `70040000..70040255`).
> 3. **Zero `import` AST enforcement**: `verify.py` parses every file under `policies/*.py` with Python's `ast` module and rejects any `import` or `from ... import ...` node.

---

## What AI Heuristic Learning Found (The "Persian Cat" Failure Modes)

Instead of fitting millions of weights via gradient descent, inspecting concrete failure rollouts exposed structural physics bugs in both naive heuristics and pretrained neural nets:

### 1. `CarRacing-v3` (`996 Bytes`): Hairpin Return-Lane Confusion & HUD-Free Speed Estimation
- **Why `2.18M`-param CNN-PPO spins out (`166.9` min score)**: On sharp `180°` U-turns, both the entry lane and the opposite return lane appear simultaneously inside the `96×96` top-down camera view, separated by a thin strip of green grass. Convolutional features frequently latch onto the brighter/wider opposite lane or lose track orientation mid-apex.
- **Contiguous Asphalt-Ribbon Tracing**: Scanning 19 green-channel rows upward from the front bumper (`y = 65 → 11`) and propagating **only road segments (`78 < G < 138`) that spatially overlap the previous row** traces the true connected ribbon through arbitrary hairpins and completely ignores disconnected return lanes.
- **4-Scalar HUD-Free Speed Observer + Stanley Control**: With `obs[84:] = 0` blacked out, a 4-scalar open-loop observer integrates throttle, brake, grass drag, and cornering tire-scrub (`s²·v`) to brake *before* hairpin entry when the connected ribbon bends sharply or exits the screen border, while a Stanley heading + speed-damped lateral law prevents over-correction spinouts.

### 2. `highway-fast-v0` (`998 Bytes`): Sensor Occlusion, Tilted OBBs & Blind MOBIL Cut-Ins
- **Exponential Target-Lane Settling vs Linear Extrapolation**: Naive constant-velocity prediction (`y + vy·t`) extrapolates lane-changing traffic straight off the highway shoulder. Snapping each neighbor's target lane `T = clip(round(y + 0.45·vy))` and decaying `T + (y - T)·0.64^u` predicts where merging traffic actually settles.
- **Distance-Gated 1-Step Memory for the 4-Car Sensor Blindspot**: `highway-fast-v0` only exposes the 4 closest vehicles. Passing a cluster of 3–4 cars temporarily hides a slow `15 m/s` truck `25m` ahead. Retaining 1-step predicted vehicles **strictly outside the farthest visible car's radius** cures sensor occlusion without hallucinating stale pre-merge ghosts.
- **Blind MOBIL Simultaneous Cut-In Guard & 3-Stage Recursive MPC**: In `HighwayEnv`, an `IDMVehicle` checking `MOBIL` into an adjacent lane `n` cannot see ego until ego physically crosses lane `n`'s boundary (`|y - n| < 0.5` lanes). Our recursive 3-stage kinematic MPC (formulated in natural lane units `1 unit = 4m` with tilted OBB lateral clearance `0.56 + 0.14·|vy|` and an 8-substep `1.6s` stage-3 braking/escape check) detects impeded adjacent vehicles poised to cut into `n` simultaneously.

### 3. `roundabout-v0` (`998 Bytes`): Circular Ring Kinematics & Proactive Inner-Ring Bypass
- Pretrained DQN (`7.8%` collision rate) struggles with curved counter-clockwise ring trajectories and late East-approach merges. Explicitly rolling out tangential ring kinematics (`R = 20m` outer ring, `R = 16m` inner ring) over a `2.8s` horizon and switching early to the inner ring (`LANE_LEFT`) whenever East-entry traffic approaches cuts collisions by **`3.3×`** (`2.3%`).

Readable, fully commented reference equivalents live in [`policies/readable/`](policies/readable/).

---

## Quick Verification & Reproduction

### 1. Instant Audit (< 0.1s, Python Standard Library Only — Zero Third-Party Packages)
Verifies zero `import` statements via `ast`, exact byte counts (`996 B`, `998 B`, `998 B`), SHA-256 checksums, and recomputes every mean, standard error, paired delta, and collision rate from raw per-episode CSV logs:

```bash
python3 verify.py
```

### 2. Full Held-Out Rollout Reproduction & 1080p Side-by-Side Video
```bash
python3 -m venv .venv
.venv/bin/pip install "gymnasium[box2d]" highway-env stable-baselines3 torch huggingface-hub matplotlib pillow

.venv/bin/python evaluate.py      # Runs all 612 paired held-out seeds (1,224 rollouts) -> results/
.venv/bin/python render_video.py  # Renders figures/results.png and 1080p figures/demo.mp4
```

---

## Repository Layout

```text
.
├── policies/
│   ├── carracing.py                 # 996 B, 0 imports — raw pixels (HUD blacked out) -> continuous control
│   ├── highway.py                   # 998 B, 0 imports — 3-stage recursive kinematic MPC + blindspot memory
│   ├── roundabout.py                # 998 B, 0 imports — circular ring rollout + proactive inner-ring bypass
│   └── readable/                    # Commented, human-readable reference equivalents
├── results/
│   ├── summary.json                 # Exact byte counts, SHA-256 digests, paired held-out statistics
│   ├── carracing100.csv             # 100 unseen tracks (seeds 1000..1099)
│   ├── highway256.csv               # 256 unseen episodes (seeds 70040000..70040255)
│   ├── roundabout256.csv            # 256 unseen episodes (seeds 70040000..70040255)
│   └── hl_iterations.json           # Dev-split Heuristic Learning iteration progression
├── figures/
│   ├── results.png                  # 3-panel held-out benchmark chart
│   └── demo.mp4                     # 1080p 30fps side-by-side video (Deep RL vs <1 KB Pure Python)
├── verify.py                        # Zero-dependency Python stdlib verifier
├── evaluate.py                      # Paired held-out benchmark harness against HuggingFace Deep RL models
└── render_video.py                  # 1080p comparison video & summary figure generator
```
