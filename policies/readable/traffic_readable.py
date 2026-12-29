"""Readable reference overview of `policies/highway.py` (998 bytes, zero imports)
and `policies/roundabout.py` (998 bytes, zero imports).

Key physical rules discovered during Heuristic Learning:
1. Highway Recursive 3-Stage Kinematic MPC in Natural Lane Units (`1 unit = 4.0m`):
   - Exact 0.2s-substep lateral steering lag (`vy = 0.4*vy + (lane - y)`) and longitudinal
     proportional speed response (`v += (target_v - v)/3`), plus tilted Oriented-Bounding-Box
     lateral clearance (`0.56 + 0.14*|vy|` lanes) and closing-speed bumper margin.
   - Exponential target-lane settling (`T + (q - T)*0.64^u`) so merging traffic settles
     smoothly onto its target lane instead of extrapolating linearly off the road shoulder.
   - Distance-gated 1-step short-term memory (`Z`) curing the 4-vehicle sensor occlusion
     blindspot without hallucinating stale pre-merge ghosts.
   - MOBIL simultaneous cut-in guard: detects impeded adjacent-lane vehicles that cannot see
     ego before ego crosses into the target lane, plus 8-substep (`1.6s`) braking/escape
     survival verification at stage 3 (`z = 2`).
2. Roundabout Tangential Ring Rollout + Early Inner-Ring Bypass:
   - Models circular counter-clockwise motion (`R=20m` outer, `R=16m` inner) and proactively
     switches into the inner ring (`LANE_LEFT`) when East-approach traffic merges onto the outer ring.
"""
from policies.highway import policy as highway_policy
from policies.roundabout import policy as roundabout_policy

__all__ = ["highway_policy", "roundabout_policy"]
