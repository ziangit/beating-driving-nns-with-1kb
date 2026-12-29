"""Readable reference equivalent of `policies/carracing.py` (996 bytes, zero imports).

Key rules discovered during 10 rounds of Heuristic Learning on dev seeds 0..15:
1. Contiguous Asphalt-Ribbon Tracing (`y = 65 -> 11`):
   In 180-degree hairpins, both the entry lane and the opposite return lane appear
   simultaneously in the 96x96 camera view separated by a narrow strip of grass.
   CNN-PPO (`igpaub/ppo-CarRacing-v2`, 2.18M params) gets confused on U-turns
   (spinning out for 155.3 pts on dev seed 2). Tracing only segments that overlap
   from the front bumper upward ignores disconnected return lanes completely.
2. Stanley Heading + Lateral Cancellation:
   Combining road tangent slope (`dx/dy`) with speed-damped lateral offset (`near - 48`)
   automatically counter-steers as the car aligns with the lane, preventing 180-deg spins.
3. HUD-Free Longitudinal Speed Observer + Preview Braking:
   The verifier blacks out `obs[84:] = 0` (no speedometer HUD). A 4-scalar open-loop
   asphalt/grass/tire-scrub observer tracks speed and brakes *before* hairpin entry
   whenever the contiguous ribbon bends sharply or vanishes off the screen border.
"""

STATE = [0.0, 0.0, 0.0, 1]  # [speed_est, prev_steer, prev_heading, last_turn_dir]


def policy(obs, step):
    if step == 0:
        STATE[:] = [0.0, 0.0, 0.0, 1]
    v_est, prev_steer, prev_head, last_dir = STATE

    # Initial camera zoom-in phase
    if step < 32:
        gas = 0.7 if step > 14 else 0.0
        STATE[0] = 0.995 * v_est + 1.45 * gas
        return 0.0, gas, 0.0

    # Sample green channel across 19 scanlines ahead of front bumper (y=65 down to y=11), stride 2 in x
    scanlines = obs[65:10:-3, ::2, 1].tolist()
    ribbon_x = []
    anchor = 48.0
    started = 0
    edge_exit = 0
    row_idx = 0
    prev_left, prev_right = 0, 94

    for row in scanlines:
        segments = []
        seg_start = -1
        x = 0
        for green in row + [0]:
            # Gray road asphalt sits strictly in green in (78, 138); grass is >180, curbs are 0 or 255
            if 78 < green < 138:
                if seg_start < 0:
                    seg_start = x
            elif seg_start >= 0:
                if x - seg_start > 3:
                    segments.append((seg_start, x - 2))
                seg_start = -1
            x += 2

        candidates = [
            seg for seg in segments
            if not started
            or (seg[0] - 4 <= anchor <= seg[1] + 4)
            or (seg[0] <= prev_right + 2 and prev_left - 2 <= seg[1])
        ]
        if candidates:
            prev_left, prev_right = min(
                candidates,
                key=lambda seg: abs(sum(seg) - 2 * anchor) if started else max(0, seg[0] - 48, 48 - seg[1]),
            )
            started = 1
            anchor = 0.5 * (prev_left + prev_right)
            if not edge_exit and row_idx > 0:
                edge_exit = (prev_right > 91) - (prev_left < 3)
            ribbon_x.append(anchor)
        elif started:
            break
        row_idx = 1

    vis = len(ribbon_x)
    if vis == 0:
        steer = 0.8 * last_dir
        brake = 0.75 if v_est > 20 else 0.0
        gas = 0.3 if v_est < 17 else 0.0
        decay = 0.96
    else:
        near = ribbon_x[0]
        i_mid = min(5, vis - 1)
        i_far = min(11, vis - 1)
        heading = (
            0.55 * (ribbon_x[i_mid] - near) / (i_mid or 1)
            + 0.45 * (ribbon_x[i_far] - near) / (i_far or 1)
        ) / 3.0

        far_shift = ribbon_x[-1] - near
        last_dir = (
            edge_exit
            or ((far_shift > 6) - (far_shift < -6))
            or ((near > 56) - (near < 40))
            or last_dir
        )

        raw_steer = (
            0.95 * heading
            + 1.2 * (near - 48.0) / (21.0 + 0.28 * v_est)
            + (heading - prev_head)
            + edge_exit * max(0, 14 - vis) * 0.045
        )
        prev_head = heading
        steer = max(-1.0, min(1.0, 0.82 * raw_steer + 0.18 * prev_steer))

        on_grass = 150 < scanlines[0][24] < 245
        max_bend = max(max(ribbon_x) - near, near - min(ribbon_x))
        target_v = (
            26.0
            if on_grass
            else max(26.5, 68.2 - 0.83 * max_bend - 2.48 * max(0, 18 - vis) - 0.65 * abs(near - 48.0))
        )

        v_err = v_est - target_v
        brake = min(0.9, 0.065 * v_err) if v_err > 2.0 else 0.0
        gas = (
            min(0.88, 0.14 - 0.065 * v_err) * max(0.25, 1.0 - 0.58 * abs(steer))
            if v_err < -0.5
            else 0.0
        )
        decay = 0.995 - 0.025 * on_grass - 0.01 * abs(steer) - 0.026 * steer * steer

    STATE[:] = [max(0.0, decay * v_est + 1.45 * gas - 4.27 * brake), steer, prev_head, last_dir]
    return steer, gas, brake
