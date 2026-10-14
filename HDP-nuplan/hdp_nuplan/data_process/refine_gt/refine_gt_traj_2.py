#!/usr/bin/env python3
"""V23: dynamics-consistent feedback rescue and reverse-aware trajectory refinement.

V23 additions:
  * Search signed-speed bicycle candidates for ANY deficient scene, rather than
    only scenes classified as reverse/stop-go/high-initial-steering.
  * Add jerk-limited GT closed-loop bicycle candidates with cross-track, heading
    and signed longitudinal speed feedback. All pass the UNCHANGED strict audit.
  * Revalidate existing input NPZ labels under the current strict criteria before
    reusing; relaxed code=3 is never silently inherited as a strict success.
  * Report generation-stage attempted/physical-valid/diverse-selected counts.
  * Existing V22 relaxed tier remains clearly labeled as source_code=3.

V22: original GT reverse detection with JSON manifest, signed-speed bicycle
rescue for stop-go/gear changes, reverse steering convention normalization
with audited provenance, measured steering recovery envelope, and reverse-speed
checking. No mask inflation or bypass of collision checks.


V21 additions over V20:
  * Rescue small-GT-displacement scenes with bounded-jerk bicycle trajectories
    from measured ego state, using diverse final-distance and gentle steering
    targets. Keep exactly the existing kinematics, swept collision, GT-deviation
    and diversity audits; no automatic relaxation of physical thresholds.
  * Treat the 0.8 rad ego steering heuristic as a schema guard rather than a
    physical reject rule. Physical checks are still applied to every proposal.
  * Make --audit-only reapply labeled relaxed-tier criteria to source_code=3,
    so independently stored successful relaxed trajectories are not mislabeled.

Original V20 behavior and detailed pipeline follow below.

V20 changes versus V19 (everything else is unchanged):
  * Proposals are built directly (differential flatness) in the GT Frenet frame:
    the lateral offset is a quintic of GT *arc length* (not time), its transition
    length grows with |offset| and speed, so the heading change it adds is
    bounded (default 0.2 rad) and the lateral profile is monotone by
    construction. Longitudinal variants are a smooth monotone time-warp of GT.
    No 80-step pure-pursuit loop is needed for the main stage (large speedup),
    and the tracker overshoot that produced S-shaped / weaving modes is gone.
    Tracked rollouts of the same smooth references remain as a second stage.
  * New hard checks: `smooth_weave` (Frenet lateral total-variation in excess of
    a single monotone/bump profile) and `comfort_lateral` (lateral accel bound,
    relative to GT). Score and diverse selection now weigh smoothness/quality
    instead of maximising spread, which used to favour the most extreme modes.
  * Actors that provably cannot touch any GT-tube candidate are culled once
    per scene before SAT (exact, follows from max_gt_xy_deviation_m).
  * Scenes still below quota get a labeled relaxed tier (code=3: zero safety
    margin/CV inflation, smaller ADE/diversity, 0.3 rad lateral heading).

Smooth longitudinal/lateral GT offsets -> bounded forward/reverse bicycle
rollout -> pose-based dynamics / GT-distance / swept collision audit -> diverse
selection. Map absence, map edges, route grids and encoded speed limits never
reject a trajectory. Missing actor futures continue from the last observation;
actors intersecting original GT can be excluded by an explicitly labeled user policy. This is a sampled NPZ surrogate,
not road-rule or continuous-time certification.

Output: original non-refined_* arrays plus refined_trajectories [7,80,3],
refined_only_valid_mask [7], refined_source_code [7], and
refined_physics_valid_mask [7]. Moving-scene acceptance requires >=3 distinct
physically valid modes. By default stop searching after that quota is reached.
Stationary scenes reuse GT in all seven slots (code=1, intentionally duplicate);
code=0 means independently validated generated mode, code=2 means GT fallback,
code=3 means a mode validated only under the labeled relaxed tier.
Moving fallback uses False validity masks; successful file processing must never
be confused with a physically certified, diverse trajectory set.

Dependencies: numpy, torch. No Shapely/SciPy/optimizer dependency.
JSON/JSONL/TXT manifests, bounded memory, CPU/multi-GPU workers, atomic NPZs,
low compression and hash-checked interrupted-run resume support large datasets.

python refine_gt_traj_v20_smooth_fast.py --json-file scenes.json --input-root npz \
    --output-dir refined --device cpu --cpu-workers <physical cores> --batch-size 32 \
    --cpu-threads-per-worker 1 --io-workers 2 --npz-compression-level 0 --skip-current
Note: --require-all-quota enforces strict moving-scene physical feasibility and
may fail when an input scene has no collision-free diverse trajectories.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from multiprocessing import get_context
from queue import Empty
import sqlite3
import os
from pathlib import Path
import sys
import tempfile
import time
import zipfile
from typing import Dict, List
import numpy as np
import torch

VERSION = 'refine_v23_1_feedback_prior_revalidation'
UNDER_THREE_THRESHOLD = 3
MODES = ('original_gt',) + tuple(f'refined_{i:02d}' for i in range(1,8))
REQ = {'ego_current_state': (10,), 'ego_agent_future': (80,3),
       'neighbor_agents_past': (32,21,11), 'static_objects': (5,10)}
HARD_FLAGS = ('nonfinite', 'gt_slot_mismatch', 'kin_acceleration',
    'kin_deceleration', 'kin_jerk', 'kin_speed', 'kin_heading', 'kin_yaw_rate',
    'kin_lateral_acceleration', 'kin_steering', 'kin_steering_rate',
    'kin_stationary_rotation', 'kin_reverse_speed', 'gt_shape', 'non_gt_too_close', 'comfort_lateral',
    'smooth_weave', 'collision', 'duplicate')
SOURCE_CODES = (0, 1, 2, 3)  # generated / stationary GT reuse / GT fallback / relaxed tier

@dataclass(frozen=True)
class Config:
    longitudinal_offsets: tuple = (-4.,-2.,0.,2.,4.)
    lateral_offsets: tuple = (-2.4,-1.2,-.6,0.,.6,1.2,2.4)
    refine_method: str = 'gt-offset'
    candidate_budget: int = 384
    feedback_rescue: bool = True
    preserve_input_modes: bool = True
    stop_at_quota: bool = True
    dt: float = .1
    ego_length: float = 5.176
    ego_width: float = 2.297
    rear_axle_to_center: float = 1.461
    wheelbase: float = 3.089
    obstacle_margin: float = .15
    max_accel: float = 2.4
    max_decel: float = 4.
    max_jerk: float = 40.
    max_speed: float = 35.
    max_reverse_speed_mps: float = 3.5
    reverse_min_distance_m: float = .30
    reverse_min_frames: int = 3
    speed_tolerance: float = .7
    max_steering_rad: float = .6
    max_steering_rate_radps: float = .6
    max_yaw_rate_radps: float = 2.2
    max_lateral_accel_mps2: float = 9.
    heading_tolerance_rad: float = .35
    numerical_accel_tol: float = .05
    numerical_jerk_tol: float = .1
    numerical_geometry_tol: float = 1e-4
    max_gt_xy_deviation_m: float = 5.
    max_gt_final_deviation_m: float = 5.
    max_gt_heading_deviation_rad: float = .5
    min_non_gt_ade_m: float = .35
    max_non_gt_ade_m: float = 3.
    diversity_ade_m: float = .5
    min_valid_modes: int = 3
    target_non_gt_modes: int = 7
    stationary_quota_exempt: bool = True
    ignore_gt_colliding_actors: bool = True
    stationary_distance_m: float = .5
    stationary_speed_mps: float = .3
    actor_future_mode: str = 'auto'
    cv_uncertainty_mps: float = .1
    max_actor_uncertainty_m: float = 1.5
    candidate_chunk: int = 32
    selection_seed_count: int = 8
    swept_substeps: int = 4
    npz_compression_level: int = 1
    # --- V20 smooth proposal shaping / smoothness audit / selection ---
    lateral_max_heading_rad: float = .2        # peak heading added by a lateral shift
    lateral_min_transition_m: float = 6.       # shortest arc length for a lateral shift
    lateral_min_transition_s: float = 2.5      # ... and at least this many seconds at mean GT speed
    lateral_transition_scales: tuple = (1., 1.6)
    max_offset_curvature_product: float = .35  # |kappa*d| bound on the inner side (no cusps)
    max_weave_m: float = .3                    # Frenet lateral back-and-forth allowance
    comfort_lateral_accel_mps2: float = 4.     # or 1.15x GT's own peak, whichever is larger
    selection_quality_weight: float = 1.
    diversity_cap_m: float = 1.5               # spread beyond this is not rewarded
    relaxed_fallback: bool = True
    actor_cull_margin_m: float = 1.

    def check(self):
        numeric=[v for v in asdict(self).values() if isinstance(v,(int,float))]
        if not all(math.isfinite(v) for v in numeric):
            raise ValueError('configuration contains NaN/Inf')
        for offsets in (self.longitudinal_offsets,self.lateral_offsets,self.lateral_transition_scales):
            if not offsets or not all(math.isfinite(x) for x in offsets):
                raise ValueError('offset grids must be nonempty and finite')
        if min(self.lateral_transition_scales)<=0 or not 0<self.lateral_max_heading_rad<1.2:
            raise ValueError('transition scales must be positive and lateral heading in (0,1.2)')
        if min(self.lateral_min_transition_m,self.lateral_min_transition_s,self.max_offset_curvature_product,
               self.max_weave_m,self.comfort_lateral_accel_mps2,self.diversity_cap_m)<=0 \
                or self.selection_quality_weight<0 or self.actor_cull_margin_m<0:
            raise ValueError('V20 smoothness/selection parameters must be positive')
        if self.refine_method!='gt-offset':
            raise ValueError('only gt-offset is supported')
        positive=('dt','ego_length','ego_width','wheelbase','max_accel','max_decel',
                  'max_jerk','max_speed','max_reverse_speed_mps','max_steering_rad','max_steering_rate_radps',
                  'max_yaw_rate_radps','max_lateral_accel_mps2','heading_tolerance_rad',
                  'max_gt_xy_deviation_m','max_gt_final_deviation_m',
                  'max_gt_heading_deviation_rad','min_non_gt_ade_m','diversity_ade_m')
        if any(getattr(self,k)<=0 for k in positive):
            raise ValueError('physical bounds must be positive')
        if min(self.obstacle_margin,self.speed_tolerance,self.numerical_accel_tol,
               self.numerical_jerk_tol,self.cv_uncertainty_mps,self.max_actor_uncertainty_m)<0:
            raise ValueError('tolerances/uncertainty must be nonnegative')
        if not 1<=self.min_valid_modes<=self.target_non_gt_modes<=7:
            raise ValueError('need 1 <= min-valid-non-gt <= target-non-gt-modes <= 7')
        if not 0<self.min_non_gt_ade_m<self.max_non_gt_ade_m<=self.max_gt_xy_deviation_m:
            raise ValueError('invalid GT distance bounds')
        if self.reverse_min_distance_m<=0 or self.reverse_min_frames<1:
            raise ValueError('reverse detection distance/frames must be positive')
        if self.candidate_budget<8 or self.candidate_chunk<1 or self.selection_seed_count<1 or self.swept_substeps<2:
            raise ValueError('invalid candidate budget, chunk, seed count or sweep subdivisions')
        if self.actor_future_mode not in ('auto','gt','cv') or not 0<=self.npz_compression_level<=9:
            raise ValueError('invalid actor future mode or compression level')

def _make_cfg(args):
    return Config(longitudinal_offsets=tuple(args.longitudinal_offsets),
        lateral_offsets=tuple(args.lateral_offsets),candidate_budget=args.candidate_budget,
        feedback_rescue=args.feedback_rescue,preserve_input_modes=args.preserve_input_modes,
        stop_at_quota=args.stop_at_quota,stationary_quota_exempt=args.stationary_gt_reuse,
        ignore_gt_colliding_actors=args.ignore_gt_colliding_actors,
        min_valid_modes=args.min_valid_modes,
        target_non_gt_modes=args.target_non_gt_modes,min_non_gt_ade_m=args.min_non_gt_ade_m,
        max_non_gt_ade_m=args.max_non_gt_ade_m,diversity_ade_m=args.diversity_ade_m,
        max_gt_xy_deviation_m=args.max_gt_deviation_m,
        max_gt_final_deviation_m=args.max_gt_final_deviation_m,
        max_gt_heading_deviation_rad=args.max_gt_heading_deviation_rad,
        actor_future_mode=args.future_actor_mode,cv_uncertainty_mps=args.cv_uncertainty_mps,
        max_speed=args.max_speed_mps,candidate_chunk=args.candidate_chunk,
        npz_compression_level=args.npz_compression_level,
        lateral_max_heading_rad=args.lateral_max_heading_rad,
        lateral_transition_scales=tuple(args.lateral_transition_scales),
        max_weave_m=args.max_weave_m,comfort_lateral_accel_mps2=args.comfort_lateral_accel,
        selection_quality_weight=args.selection_quality_weight,diversity_cap_m=args.diversity_cap_m,
        relaxed_fallback=args.relaxed_fallback,
        reverse_min_distance_m=args.reverse_min_distance_m, reverse_min_frames=args.reverse_min_frames)


def _relaxed_cfg(cfg):
    """Labeled rescue tier (source code 3). Kinematic limits stay identical;
    only safety margins, CV inflation, ADE/diversity and smooth-shift limits relax."""
    return replace(cfg, obstacle_margin=0., cv_uncertainty_mps=0., max_actor_uncertainty_m=0.,
                   min_non_gt_ade_m=min(cfg.min_non_gt_ade_m, .2),
                   diversity_ade_m=min(cfg.diversity_ade_m, .3),
                   lateral_max_heading_rad=max(cfg.lateral_max_heading_rad, .3),
                   lateral_min_transition_s=min(cfg.lateral_min_transition_s, 1.8),
                   max_weave_m=max(cfg.max_weave_m, .5),
                   comfort_lateral_accel_mps2=max(cfg.comfort_lateral_accel_mps2, cfg.max_lateral_accel_mps2))

def build_parser():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--json-file',default='/root/planner/HDP-nuplan/hdp_nuplan/data_process/refine_data/refine_rejected_scenes.json')
    p.add_argument('--input-root',default='/root/autodl-tmp/preprocess2')
    p.add_argument('--output-dir',default='/root/autodl-tmp/preprocess_refine')
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    p.add_argument('--gpus',default='all')
    p.add_argument('--cpu-workers',type=int,default=min(48, max(1,os.cpu_count() or 1)))
    p.add_argument('--cpu-threads-per-worker',type=int,default=2)
    p.add_argument('--batch-size',type=int,default=256)
    p.add_argument('--load-chunk-size',type=int,default=1024)
    p.add_argument('--io-workers',type=int,default=16)
    p.add_argument('--candidate-budget',type=int,default=384)
    p.add_argument('--no-preserve-input-modes', dest='preserve_input_modes', action='store_false', default=True,
                   help='disable revalidation and preservation of existing valid NPZ modes')
    p.add_argument('--no-feedback-rescue', dest='feedback_rescue', action='store_false', default=True,
                   help='disable the V23 feedback bicycle candidate generator')
    p.add_argument('--candidate-chunk',type=int,default=128)
    p.add_argument('--longitudinal-offsets',type=float,nargs='+',default=[-4.,-2.,0.,2.,4.])
    p.add_argument('--lateral-offsets',type=float,nargs='+',default=[-2.4,-1.2,-.6,0.,.6,1.2,2.4])
    p.add_argument('--lateral-transition-scales',type=float,nargs='+',default=[1.,1.6])
    p.add_argument('--lateral-max-heading-rad',type=float,default=.2,
                   help='peak heading change a lateral shift may add (smaller = straighter modes)')
    p.add_argument('--max-weave-m',type=float,default=.3,
                   help='reject modes whose Frenet lateral offset goes back and forth by more than this')
    p.add_argument('--comfort-lateral-accel',type=float,default=4.)
    p.add_argument('--selection-quality-weight',type=float,default=1.)
    p.add_argument('--diversity-cap-m',type=float,default=1.5)
    p.add_argument('--no-relaxed-fallback',dest='relaxed_fallback',action='store_false',default=True,
                   help='disable the labeled relaxed rescue tier (source code 3)')
    p.add_argument('--refine-method',choices=('gt-offset',),default='gt-offset')
    p.add_argument('--min-valid-non-gt','--min-valid-modes',dest='min_valid_modes',type=int,default=3)
    p.add_argument('--target-non-gt-modes',type=int,default=7)
    p.add_argument('--stop-at-quota',dest='stop_at_quota',action='store_true',default=True,
                   help='stop once the minimum number of valid motion modes is reached (default)')
    p.add_argument('--search-all-seven',dest='stop_at_quota',action='store_false',
                   help='spend more search time attempting seven diverse motion modes')
    p.add_argument('--strict-collision-all',dest='ignore_gt_colliding_actors',action='store_false',default=True,
                   help='disable GT-colliding actor exemption; check all obstacles')
    p.add_argument('--strict-stationary',dest='stationary_gt_reuse',action='store_false',default=True,
                   help='disable fast GT reuse on stationary scenes')
    p.add_argument('--min-non-gt-ade-m',type=float,default=.35)
    p.add_argument('--max-non-gt-ade-m',type=float,default=3.)
    p.add_argument('--diversity-ade-m',type=float,default=.5)
    p.add_argument('--max-gt-deviation-m',type=float,default=5.)
    p.add_argument('--max-gt-final-deviation-m',type=float,default=5.)
    p.add_argument('--max-gt-heading-deviation-rad',type=float,default=.5)
    p.add_argument('--max-speed-mps',type=float,default=35.)
    p.add_argument('--future-actor-mode',choices=('auto','gt','cv'),default='auto')
    p.add_argument('--reverse-min-distance-m',type=float,default=.30,
                   help='minimum reverse longitudinal travel in GT to label a reverse scene')
    p.add_argument('--reverse-min-frames',type=int,default=3,
                   help='minimum GT time steps with >=2 cm signed reverse progress')
    p.add_argument('--reverse-json-path',help='JSON output listing reverse-trajectory NPZ filenames; default: <output-dir>/reverse_trajectory_scenes.json')
    p.add_argument('--reverse-only',action='store_true',
                   help='scan GT and save reverse JSON without running refinement or requiring CUDA')
    p.add_argument('--cv-uncertainty-mps',type=float,default=.1)
    p.add_argument('--npz-compression-level',type=int,choices=range(10),default=0)
    p.add_argument('--skip-current',action='store_true')
    p.add_argument('--audit-only',action='store_true')
    p.add_argument('--allow-inplace',action='store_true')
    p.add_argument('--require-all-quota',action='store_true')
    p.add_argument('--under-three-json-path','--under-three-json',dest='under_three_json_path')
    p.add_argument('--report-every',type=int,default=1000)
    return p


def _reverse_gt_metrics(record, cfg):
    """Classify *original GT*, never padded/inferred refinements.

    Use heading-aligned signed rear-axle displacement rather than global x;
    ignore sub-2cm steps to suppress stationary trajectory jitter.
    """
    gt = np.asarray(record['ego_agent_future'], dtype=np.float64)
    if gt.ndim != 2 or gt.shape[1] != 3 or len(gt) < 1 or not np.isfinite(gt).all():
        raise ValueError('reverse detection requires finite ego_agent_future [T,3]')
    dx = np.diff(np.concatenate((np.zeros((1, 2)), gt[:, :2])), axis=0)
    prev = np.concatenate(([0.], gt[:-1, 2]))
    dyaw = np.arctan2(np.sin(gt[:, 2] - prev), np.cos(gt[:, 2] - prev))
    mid = prev + .5 * dyaw
    signed = (dx * np.stack((np.cos(mid), np.sin(mid)), axis=1)).sum(axis=1)
    backwards = signed < -.02
    distance = float(-signed[backwards].sum())
    reverse_steps = int(backwards.sum())
    starts = np.flatnonzero(backwards & ~np.r_[False, backwards[:-1]])
    ends = np.flatnonzero(backwards & ~np.r_[backwards[1:], False])
    return {'has_reverse': bool(distance >= cfg.reverse_min_distance_m and
                                reverse_steps >= cfg.reverse_min_frames),
            'reverse_distance_m': round(distance, 6),
            'reverse_steps': reverse_steps,
            'reverse_segments': [[int(a), int(b + 1)] for a, b in zip(starts, ends)],
            'initial_signed_speed_mps': float(np.asarray(record['ego_current_state'])[4])
            if 'ego_current_state' in record else None}


def _effective_initial_steering(values, cfg):
    """Normalize a documented reverse steering-sign ambiguity via first GT steps.

    In some exported reverse scenes ego_current_state[8] has the opposite sign
    from yaw_rate / signed rear-axle travel. Detect only when the evidence is
    strong and consistent; preserve the raw NPZ and disclose the correction.
    """
    gt = values['ego_agent_future']
    state = values['ego_current_state']
    prev_yaw = torch.cat((gt.new_zeros(gt.shape[0], 1), gt[:, :-1, 2]), 1)
    dyaw = _wrap(gt[..., 2] - prev_yaw)
    pos = torch.cat((gt.new_zeros(gt.shape[0], 1, 2), gt[:, :-1, :2]), 1)
    step = gt[..., :2] - pos
    mid = prev_yaw + .5 * dyaw
    signed = (step * torch.stack((mid.cos(), mid.sin()), -1)).sum(-1)
    moving_reverse = signed[:, :8] < -.025
    # Median over moving samples avoids a stationary heading jitter decision.
    safe_signed = torch.where(signed.abs() > .025, signed, torch.ones_like(signed))
    inferred = torch.atan(cfg.wheelbase * dyaw / safe_signed)
    signed_infer = inferred[:, :8]
    # Prefer the opposite sign only if it is materially closer on the first
    # reverse steps, and the current speed actually indicates backing up.
    denom = moving_reverse.sum(-1).clamp_min(1)
    disagreement = ((signed_infer - state[:, None, 8]).abs() * moving_reverse).sum(-1) / denom
    flipped = ((signed_infer + state[:, None, 8]).abs() * moving_reverse).sum(-1) / denom
    flip = ((state[:, 4] < -.12) & (moving_reverse.sum(-1) >= 3)
            & (state[:, 8].abs() > .12) & (flipped + .15 < disagreement))
    return torch.where(flip, -state[:, 8], state[:, 8]), flip


def _wrap(x):
    return torch.atan2(torch.sin(x), torch.cos(x))


def _input_fingerprint(record, cfg=None):
    digest = hashlib.sha256()
    for key in sorted(k for k in record if not k.startswith("refined_")):
        arr = np.ascontiguousarray(record[key])
        digest.update(key.encode())
        digest.update(str(arr.shape).encode())
        digest.update(str(arr.dtype).encode())
        digest.update(arr.tobytes())
    return digest.hexdigest()


def _label_fingerprint(record):
    digest = hashlib.sha256()
    for key in sorted(k for k in record if k.startswith("refined_") and k != "refined_artifact_sha256"):
        arr = np.ascontiguousarray(record[key])
        digest.update(key.encode())
        digest.update(str(arr.shape).encode())
        digest.update(str(arr.dtype).encode())
        digest.update(arr.tobytes())
    return digest.hexdigest()


def _read_npz(path):
    with open(path, "rb") as handle, np.load(handle, allow_pickle=False) as f:
        data = {k: f[k] for k in f.files}
    for key, shape in REQ.items():
        if key not in data or data[key].shape != shape:
            raise ValueError(f"{key}: expected {shape}, got {None if key not in data else data[key].shape}")
        if data[key].dtype.kind not in "biuf" or not np.isfinite(data[key]).all():
            raise ValueError(f"{key}: need finite numeric array")
    state = data["ego_current_state"]
    if np.linalg.norm(state[:2]) > 0.05 or np.linalg.norm(state[2:4] - [1., 0.]) > 0.05:
        raise ValueError("ego_current_state does not use the local initial rear-axle frame")
    # Schema check only. In near-stop scenes a kinematically inferred steer
    # can slightly exceed the nominal 0.8-rad guard; the actual physical
    # constraints are enforced later on generated trajectories.
    if abs(state[8]) > math.pi:
        raise ValueError("ego_current_state[8] outside plausible radian range; review schema")
    if "ego_past" in data:
        past = data["ego_past"]
        if past.shape != (21, 10) or not np.isfinite(past).all():
            raise ValueError("ego_past: expected finite (21,10)")
        if np.linalg.norm(past[-1, :2]) > 0.05 or abs(past[-1, 2]) > 0.05:
            raise ValueError("ego_past last pose disagrees with the local frame")
        if abs(past[-1, 7] - 2.297) > 0.1 or abs(past[-1, 8] - 5.176) > 0.1:
            raise ValueError("non-Pacifica geometry: review configured rear-axle footprint")
    if "neighbor_agents_future" in data and data["neighbor_agents_future"].shape != (32, 80, 3):
        raise ValueError("neighbor_agents_future: expected (32,80,3)")
    for key in ("neighbor_agents_future_valid_mask", "neighbor_agents_future_mask"):
        if key in data and (data[key].shape != (32, 80) or not np.isfinite(data[key]).all()
                            or not np.isin(data[key], [0, 1]).all()):
            raise ValueError(f"{key}: expected binary (32,80)")
    history = data["neighbor_agents_past"]
    declared = ((history[..., 8:11].sum(-1) > .5) & (history[..., 6] > .1) & (history[..., 7] > .1))
    observed = declared & (np.linalg.norm(history[..., 2:4], axis=-1) > .5)
    if (declared.any(-1) & ~observed.any(-1)).any():
        raise ValueError("declared neighbor has no usable observed heading/pose")
    static = data["static_objects"]
    declared_static = ((static[..., 6:10].sum(-1) > .5) & (static[..., 4] > .05) & (static[..., 5] > .05))
    if (declared_static & (np.linalg.norm(static[..., 2:4], axis=-1) <= .5)).any():
        raise ValueError("declared static object has no usable heading/pose")
    return data


def _stack(records: List[Dict], device, cfg):
    values = {k: torch.as_tensor(np.stack([r[k] for r in records]), device=device).float() for k in REQ}
    if cfg.actor_future_mode == "gt" and not all("neighbor_agents_future" in r for r in records):
        raise ValueError("--future-actor-mode gt requires neighbor_agents_future in every NPZ")
    futures, masks, available = [], [], []
    for r in records:
        use = cfg.actor_future_mode != "cv" and "neighbor_agents_future" in r
        future = r["neighbor_agents_future"] if use else np.zeros((32, 80, 3), np.float32)
        key = next((k for k in ("neighbor_agents_future_valid_mask", "neighbor_agents_future_mask") if k in r), None)
        if use and key:
            mask = np.asarray(r[key], bool) & np.isfinite(future).all(-1)
        else:
            # Without a mask, an all-zero pose at the origin is ambiguous, NOT
            # proof the actor vanished. Use inflated CV fallback in that case.
            mask = np.isfinite(future).all(-1) & (np.abs(future).sum(-1) > 1e-9) if use else np.zeros((32, 80), bool)
        futures.append(np.nan_to_num(future, nan=0., posinf=0., neginf=0.))
        masks.append(mask)
        available.append(use)
    values["_actor_future"] = torch.as_tensor(np.stack(futures), device=device).float()
    values["_actor_future_mask"] = torch.as_tensor(np.stack(masks), device=device).bool()
    values["_actor_future_available"] = torch.as_tensor(available, device=device).bool()
    return values


def _prepare_actors(values, cfg):
    """Recover last observed actor, then GT-or-CV future with explicit uncertainty.

    A padded final past frame does not erase an actor observed earlier. Optional
    future masks disambiguate a real actor whose future pose is exactly zero.
    """
    history, stat = values["neighbor_agents_past"], values["static_objects"]
    B, N, H, _ = history.shape
    T = values["ego_agent_future"].shape[1]
    observed = ((history[..., 8:11].sum(-1) > .5) & (history[..., 6] > .1)
                & (history[..., 7] > .1) & (history[..., 2:4].norm(dim=-1) > .5))
    indices = torch.arange(H, device=history.device)[None, None].expand(B, N, H)
    last = torch.where(observed, indices, -torch.ones_like(indices)).amax(-1)
    valid_dyn = last >= 0
    state = history.gather(2, last.clamp_min(0)[..., None, None].expand(-1, -1, 1, 11)).squeeze(2)
    age = (H - 1 - last.clamp_min(0)).float() * cfg.dt
    current_pos = state[..., :2] + age[..., None] * state[..., 4:6]
    current_yaw = torch.atan2(state[..., 3], state[..., 2])
    time = torch.arange(T + 1, device=history.device, dtype=history.dtype) * cfg.dt
    fallback = current_pos[:, None] + state[:, None, :, 4:6] * time[None, :, None, None]
    fallback_yaw = current_yaw[:, None].expand(B, T + 1, N)
    future = values["_actor_future"].transpose(1, 2)
    future_mask = values["_actor_future_mask"].transpose(1, 2) & valid_dyn[:, None]
    pos = torch.cat((current_pos[:, None], torch.where(future_mask[..., None], future[..., :2], fallback[:, 1:])), 1)
    yaw = torch.cat((current_yaw[:, None], torch.where(future_mask, future[..., 2], fallback_yaw[:, 1:])), 1)
    cv_used = torch.cat(((age > 0)[:, None], ~future_mask), dim=1) & valid_dyn[:, None]
    uncertainty = (cfg.cv_uncertainty_mps * (time[None, :, None] + age[:, None])).clamp(max=cfg.max_actor_uncertainty_m)
    uncertainty = torch.where(cv_used, uncertainty, torch.zeros_like(uncertainty))
    valid_sta = ((stat[..., 6:10].sum(-1) > .5) & (stat[..., 4] > .05)
                 & (stat[..., 5] > .05) & (stat[..., 2:4].norm(dim=-1) > .5))
    stat_pos = stat[:, None, :, :2].expand(B, T + 1, -1, -1)
    stat_yaw = torch.atan2(stat[..., 3], stat[..., 2])[:, None].expand(B, T + 1, -1)
    actor_valid = torch.cat((valid_dyn, valid_sta), dim=1)[:, None].expand(-1, T + 1, -1)
    return {
        "pos": torch.cat((pos, stat_pos), dim=2), "yaw": torch.cat((yaw, stat_yaw), dim=2),
        "length": torch.cat((state[..., 7], stat[..., 5]), 1),
        "width": torch.cat((state[..., 6], stat[..., 4]), 1), "valid": actor_valid,
        "uncertainty": torch.cat((uncertainty, torch.zeros_like(stat_pos[..., 0])), dim=2),
        "future_uncertain": cv_used.any(dim=(1, 2)),
    }


def _swept_poses(pred, substeps):
    initial = torch.zeros_like(pred[:, :, :1])
    previous = torch.cat((initial, pred[:, :, :-1]), dim=2)
    fractions = torch.arange(1, substeps + 1, device=pred.device, dtype=pred.dtype) / substeps
    xy = previous[..., None, :2] + fractions[None, None, None, :, None] * (pred - previous)[..., None, :2]
    yaw = previous[..., None, 2] + fractions[None, None, None] * _wrap(pred[..., 2] - previous[..., 2])[..., None]
    inter = torch.cat((xy, _wrap(yaw)[..., None]), -1).flatten(2, 3)
    return torch.cat((initial, inter), 2)


def _swept_actors(actors, substeps):
    pos, yaw = actors["pos"], actors["yaw"]
    f = torch.arange(1, substeps + 1, device=pos.device, dtype=pos.dtype) / substeps
    xy = pos[:, :-1, None] + f[None, None, :, None, None] * (pos[:, 1:] - pos[:, :-1])[:, :, None]
    # OBBs are invariant under 180-degree flips. Avoid false swept collisions
    # from heading labels that jump by pi between two sampled timesteps.
    box_delta = .5 * _wrap(2 * (yaw[:, 1:] - yaw[:, :-1]))
    angle = yaw[:, :-1, None] + f[None, None, :, None] * box_delta[:, :, None]
    valid = (actors["valid"][:, :-1] | actors["valid"][:, 1:])[:, :, None].expand(-1, -1, substeps, -1)
    inflation = torch.maximum(actors["uncertainty"][:, :-1], actors["uncertainty"][:, 1:])[:, :, None].expand_as(valid)
    return {
        "pos": torch.cat((pos[:, :1], xy.flatten(1, 2)), dim=1),
        "yaw": torch.cat((yaw[:, :1], _wrap(angle).flatten(1, 2)), dim=1),
        "valid": torch.cat((actors["valid"][:, :1], valid.flatten(1, 2)), dim=1),
        "uncertainty": torch.cat((actors["uncertainty"][:, :1], inflation.flatten(1, 2)), dim=1),
        "length": actors["length"], "width": actors["width"],
    }


def _sat_collision(pred, actors, cfg):
    """OBB SAT at initial pose AND all sampled sweep times (not continuous CCD)."""
    yaw = pred[..., 2]
    long = torch.stack((yaw.cos(), yaw.sin()), -1)[..., None, :]
    lat = torch.stack((-yaw.sin(), yaw.cos()), -1)[..., None, :]
    center = pred[..., :2] + cfg.rear_axle_to_center * long[..., 0, :]
    diff = actors["pos"][:, None] - center[..., None, :]
    along = torch.stack((actors["yaw"].cos(), actors["yaw"].sin()), -1)[:, None]
    across = torch.stack((-actors["yaw"].sin(), actors["yaw"].cos()), -1)[:, None]
    al = actors["length"][:, None, None] / 2 + actors["uncertainty"][:, None]
    aw = actors["width"][:, None, None] / 2 + actors["uncertainty"][:, None]
    el, ew = cfg.ego_length / 2 + cfg.obstacle_margin, cfg.ego_width / 2 + cfg.obstacle_margin
    hit = actors["valid"][:, None].expand(-1, pred.shape[1], -1, -1).clone()
    for axis in (long, lat, along, across):
        distance = (diff * axis).sum(-1).abs()
        re = el * (long * axis).sum(-1).abs() + ew * (lat * axis).sum(-1).abs()
        ra = al * (along * axis).sum(-1).abs() + aw * (across * axis).sum(-1).abs()
        hit &= distance <= re + ra + cfg.numerical_geometry_tol
    return hit


@torch.no_grad()
def select_diverse_candidates(pool, pool_valid, pool_score, cfg):
    """Multi-seed greedy selection maximizes feasible count, then quality.

    Memory is O(B*seeds*pool*T), not an all-pairs [B,P,P,T,2] allocation. Trying
    several seeds avoids a high-score central mode blocking three outer modes.
    Selection is ONLY offline label construction. Training consumes all positives.
    """
    B, P, T, D = pool.shape
    capacity = len(MODES) - 1
    xy = pool[..., :2]
    gt_ade = (xy - xy[:, :1]).norm(dim=-1).mean(-1)
    eligible = pool_valid & (gt_ade >= cfg.min_non_gt_ade_m - 1e-5)
    eligible[:, 0] = False
    R = min(cfg.selection_seed_count, max(P - 1, 1))
    seed_score = pool_score.masked_fill(~eligible, -torch.inf)
    seeds = seed_score.topk(R, dim=1).indices
    work = eligible[:, None].expand(-1, R, -1).clone()
    ids = torch.zeros((B, R, capacity), device=pool.device, dtype=torch.long)
    masks = torch.zeros((B, R, capacity), device=pool.device, dtype=torch.bool)
    min_distance = pool_score.new_full((B, R, P), torch.inf)
    quality = torch.tanh(pool_score[:, None])
    for slot in range(capacity):
        if slot == 0:
            ix = seeds
        else:
            utility = min_distance.clamp(max=cfg.diversity_cap_m) + cfg.selection_quality_weight * quality
            ix = utility.masked_fill(~work, -torch.inf).argmax(-1)
        good = work.gather(2, ix[..., None]).squeeze(-1)
        ids[..., slot] = torch.where(good, ix, torch.zeros_like(ix))
        masks[..., slot] = good
        selected_xy = xy.gather(1, ix[..., None, None].expand(-1, -1, T, 2))
        distance = (selected_xy[:, :, None] - xy[:, None]).norm(dim=-1).mean(-1)
        min_distance = torch.where(good[..., None], torch.minimum(min_distance, distance), min_distance)
        work &= ~good[..., None] | (distance >= cfg.diversity_ade_m - 1e-5)
        work.scatter_(2, ix[..., None], False)
    counts = masks.sum(-1)
    selected_scores = pool_score[:, None].expand(-1, R, -1).gather(2, ids)
    utility = counts.float() * 1000. + torch.where(masks, selected_scores, torch.zeros_like(selected_scores)).sum(-1)
    trial = utility.argmax(1)
    chosen = ids.gather(1, trial[:, None, None].expand(-1, 1, capacity)).squeeze(1)
    chosen_mask = masks.gather(1, trial[:, None, None].expand(-1, 1, capacity)).squeeze(1)
    # Greedy selection can miss a feasible triple. A rare, exact graph-triangle
    # rescue protects the default three-positive acceptance threshold.
    need_rescue = (chosen_mask.sum(1) < 3) & (eligible.sum(1) >= 3)
    if need_rescue.any():
        scene_indices = need_rescue.nonzero().flatten()
        rescue_ids, rescue_mask = _rescue_diverse_triple(pool[scene_indices], eligible[scene_indices], pool_score[scene_indices], cfg)
        better = rescue_mask.sum(1) > chosen_mask[scene_indices].sum(1)
        chosen[scene_indices] = torch.where(better[:, None], rescue_ids, chosen[scene_indices])
        chosen_mask[scene_indices] = torch.where(better[:, None], rescue_mask, chosen_mask[scene_indices])
    selected_ids = torch.cat((torch.zeros_like(chosen[:, :1]), chosen), 1)
    selected_mask = torch.cat((pool_valid[:, :1], chosen_mask), 1)
    output = pool.gather(1, selected_ids[..., None, None].expand(-1, -1, T, D))
    return output, selected_mask, selected_ids


def _rescue_diverse_triple(pool, eligible, score, cfg):
    """Exact feasible-triple search, restricted to already physically valid modes."""
    B = pool.shape[0]
    capacity = len(MODES) - 1
    count = int(eligible.sum(1).amax().item())
    order = eligible.long().argsort(dim=1, descending=True, stable=True)[:, :count]
    good = eligible.gather(1, order)
    compact = pool.gather(1, order[..., None, None].expand(-1, -1, 80, 3))[..., :2]
    quality = score.gather(1, order)
    pair_distance = score.new_empty(B, count, count)
    for i in range(0, count, 8):
        distance = (compact[:, i:i + 8, None] - compact[:, None]).norm(dim=-1).mean(-1)
        pair_distance[:, i:i + 8] = distance
    compatible = ((pair_distance >= cfg.diversity_ade_m - 1e-5)
                  & good[:, :, None] & good[:, None, :])
    compatible &= ~torch.eye(count, device=pool.device, dtype=torch.bool)[None]
    common_count = compatible.float() @ compatible.float()
    triangle_edge = compatible & (common_count > 0)
    pair_utility = quality[:, :, None] + quality[:, None]
    edge = pair_utility.masked_fill(~triangle_edge, -torch.inf).flatten(1).argmax(1)
    first, second = edge // count, edge % count
    first_neighbors = compatible.gather(1, first[:, None, None].expand(-1, 1, count)).squeeze(1)
    second_neighbors = compatible.gather(1, second[:, None, None].expand(-1, 1, count)).squeeze(1)
    common = first_neighbors & second_neighbors
    third = quality.masked_fill(~common, -torch.inf).argmax(1)
    exists = triangle_edge.flatten(1).any(1)
    selected = torch.zeros((B, capacity), device=pool.device, dtype=torch.long)
    mask = torch.zeros((B, capacity), device=pool.device, dtype=torch.bool)
    selected[:, :3] = torch.stack((first, second, third), 1)
    mask[:, :3] = exists[:, None]
    distances = pair_distance.gather(1, selected[:, :3, None].expand(-1, -1, count)).amin(1)
    work = good & (distances >= cfg.diversity_ade_m - 1e-5) & exists[:, None]
    for slot in range(3, capacity):
        utility = distances.clamp(max=cfg.diversity_cap_m) + cfg.selection_quality_weight * torch.tanh(quality)
        ix = utility.masked_fill(~work, -torch.inf).argmax(1)
        accepted = work.gather(1, ix[:, None]).squeeze(1)
        selected[:, slot], mask[:, slot] = ix, accepted
        new_distance = pair_distance.gather(1, ix[:, None, None].expand(-1, 1, count)).squeeze(1)
        distances = torch.where(accepted[:, None], torch.minimum(distances, new_distance), distances)
        work &= ~accepted[:, None] | (new_distance >= cfg.diversity_ade_m - 1e-5)
        work.scatter_(1, ix[:, None], False)
    original_ids = order.gather(1, selected)
    original_ids = torch.where(mask, original_ids, torch.zeros_like(original_ids))
    return original_ids, mask


def _subset(tree, indices):
    if isinstance(tree, dict):
        return {k: _subset(v, indices) for k, v in tree.items()}
    if isinstance(tree, list):
        return [tree[i] for i in indices.cpu().tolist()]
    return tree.index_select(0, indices)


def _save_atomic(dst, payload, compression_level=1):
    """Immediately save complete NPZ atomically, using fast optional compression.

    ZIP_STORED at level 0 trades disk/network bytes for CPU speed. Other levels
    use standard DEFLATE NPZ format; no content or numeric precision changes.
    """
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="." + dst.stem + ".", suffix=".npz", dir=dst.parent)
    os.close(fd)
    try:
        with zipfile.ZipFile(temporary, "w", allowZip64=True,
                             compression=(zipfile.ZIP_STORED if compression_level == 0 else zipfile.ZIP_DEFLATED),
                             compresslevel=(None if compression_level == 0 else compression_level)) as archive:
            for key, value in payload.items():
                with archive.open(f"{key}.npy", "w", force_zip64=True) as target:
                    np.lib.format.write_array(target, np.asanyarray(value), allow_pickle=False)
        os.replace(temporary, dst)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


@contextmanager
def _atomic_text(dst):
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="." + dst.stem + ".", suffix=dst.suffix, dir=dst.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            yield f
        os.replace(temporary, dst)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _atomic_json(dst, obj):
    with _atomic_text(dst) as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)


def _npz_candidate_valid(record):
    """Two-field label schema, independent from the original GT/map keys."""
    if "refined_trajectories" not in record or "refined_only_valid_mask" not in record:
        return False
    trajectories = np.asarray(record["refined_trajectories"])
    mask = np.asarray(record["refined_only_valid_mask"])
    core=(trajectories.shape == (7, 80, 3) and np.isfinite(trajectories).all()
          and mask.shape == (7,) and mask.dtype.kind in "biu" and np.isin(mask, [0, 1]).all())
    if not core:
        return False
    if 'refined_source_code' in record:
        codes=np.asarray(record['refined_source_code'])
        if codes.shape!=(7,) or not np.isin(codes,SOURCE_CODES).all():
            return False
    if 'refined_gt_ignored_actor_mask' in record:
        ignored=np.asarray(record['refined_gt_ignored_actor_mask'])
        if ignored.shape!=(37,) or ignored.dtype.kind not in "biu" or not np.isin(ignored,[0,1]).all():return False
    if 'refined_physics_valid_mask' in record:
        physical=np.asarray(record['refined_physics_valid_mask'])
        if physical.shape!=(7,) or physical.dtype.kind not in 'biu' or not np.isin(physical,[0,1]).all():
            return False
    return True


def _source_payload(record):
    """Keep every original non-refinement array unchanged, including all map keys.

    Old refinement runs can have dozens of refined_* keys. Remove them rather
    than unintentionally retaining stale or contradictory metadata.
    """
    return {key: value for key, value in record.items() if not key.startswith("refined_")}


def _static_from_record(record, cfg):
    gt = np.asarray(record["ego_agent_future"])
    state = np.asarray(record["ego_current_state"])
    return bool((np.linalg.norm(gt[:, :2], axis=-1).max() < cfg.stationary_distance_m)
                and (np.linalg.norm(gt[-1, :2] - gt[0, :2]) < cfg.stationary_distance_m)
                and (np.linalg.norm(state[4:6]) < cfg.stationary_speed_mps))


def _audit_input_modes(record):
    """Accept new seven-only labels plus old GT+7 / GT+6 audit archives."""
    if "refined_trajectories" not in record:
        raise ValueError("--audit-only requires refined_trajectories in input NPZ")
    traj = np.asarray(record["refined_trajectories"], np.float32)
    gt = np.asarray(record["ego_agent_future"], np.float32)
    if traj.ndim != 3 or traj.shape[1:] != (80, 3) or traj.shape[0] not in (7, 8):
        raise ValueError("--audit-only needs refined_trajectories [7,80,3] or [8,80,3]")
    if not np.isfinite(traj).all():
        raise ValueError("--audit-only requires finite trajectories")
    if traj.shape[0] == 8:
        if not np.allclose(traj[0], gt, atol=1e-4, rtol=0):
            raise ValueError("legacy [8,80,3] labels must have GT in slot zero")
        return traj
    if _npz_candidate_valid(record):
        return np.concatenate((gt[None], traj), 0)
    # Old [7,80,3] files frequently used slot zero for GT, with six non-GT.
    if np.max(np.abs(traj[0] - gt)) < 0.002 and "refined_valid_mask" in record:
        return np.concatenate((traj, gt[None]), 0)
    return np.concatenate((gt[None], traj), 0)


def _safe_destination(out, rel):
    dst = out / rel
    if not dst.resolve().is_relative_to(out.resolve()):
        raise ValueError(f"output path escapes root: {rel}")
    return dst


def _quota_met(mask, stationary, cfg):
    # Reused GT slots are legitimate supervised *copies*, not certified distinct modes.
    return bool(np.asarray(mask[1:],bool).all()) if stationary and cfg.stationary_quota_exempt else int(mask[1:].sum()) >= cfg.min_valid_modes


def _row_from_labels(rel, mask, score, stationary, reasons, cfg, pool_counts=None,
                     pool_size=0, rounds=0, old_mask=None, audit_only=False):
    non_gt_n = int(mask[1:].sum())
    exemption = bool(stationary and cfg.stationary_quota_exempt)
    quota = _quota_met(mask, stationary, cfg)
    best = int(np.argmax(np.where(mask, score, -np.inf))) if quota else -1
    row = {
        "file": str(rel), "status": "accepted" if quota else "rejected",
        "valid_count": int(mask.sum()), "gt_valid": bool(mask[0]),
        "valid_indices": np.flatnonzero(mask).tolist(), "best_idx": best,
        "non_gt_valid_count": non_gt_n, "quota_met": quota,
        "required_non_gt_count": 0 if exemption else cfg.min_valid_modes,
        "target_non_gt_count": 0 if exemption else cfg.target_non_gt_modes,
        "target_non_gt_met": bool(not exemption and non_gt_n >= cfg.target_non_gt_modes),
        "all_seven_non_gt_valid": bool(not exemption and non_gt_n == len(MODES) - 1),
        "distinct_non_gt_count": 0 if exemption else non_gt_n,
        "stationary_gt_reused": exemption,
        "stationary_quota_exempt": exemption,
        "training_ready": quota and not audit_only, "audit_only": audit_only,
        "gt_stationary": bool(stationary), "rejected_reasons": reasons,
        "pool_failure_counts": pool_counts or {}, "pool_size": int(pool_size),
        "search_rounds": int(rounds),
        "scene_rejection_reason": None if quota else (
            ("stationary_gt_failed_surrogate_audit" if exemption else "stationary_no_artificial_diversity")
            if stationary else "insufficient_valid_distinct_non_gt"),
        "previous_valid_count": None if old_mask is None else int(np.asarray(old_mask, bool).sum()),
    }
    if audit_only and old_mask is not None:
        old = np.asarray(old_mask, bool)
        if len(old) < len(mask):
            old = np.pad(old, (0, len(mask) - len(old)))
        row["old_mask_false_positive"] = int((old & ~mask).sum())
        row["old_mask_false_negative"] = int((~old & mask).sum())
    return row


def _save_unvalidated_fallback(out, rel, raw, cfg, config_hash, exc):
    """Even engine errors save seven GT copies, all masked False.

    This does NOT imply GT is impossible; no refinement audit was completed.
    Errors are recorded exclusively in the external JSON/JSONL reports.
    """
    gt = np.asarray(raw["ego_agent_future"], np.float32)
    if gt.shape != (80, 3) or not np.isfinite(gt).all():
        raise ValueError("cannot write fallback without finite GT [80,3]")
    payload = _source_payload(raw)
    payload["refined_trajectories"] = np.broadcast_to(gt, (7, 80, 3)).copy()
    payload["refined_only_valid_mask"] = np.zeros(7, np.bool_)
    payload["refined_source_code"] = np.full(7, 2, np.uint8)
    payload["refined_physics_valid_mask"] = np.zeros(7, np.bool_)
    payload["refined_gt_ignored_actor_mask"] = np.zeros(37, np.bool_)
    _save_atomic(_safe_destination(out, rel), payload, cfg.npz_compression_level)


class _DiskResumeIndex:
    """Bounded-memory resume lookups; worker connections are read-only."""

    def __init__(self, db_path):
        self.conn = sqlite3.connect(f"file:{Path(db_path).resolve()}?mode=ro", uri=True)

    def get(self, filename):
        result = self.conn.execute("SELECT row_json FROM existing WHERE filename=?", (filename,)).fetchone()
        return json.loads(result[0]) if result else None

    def close(self):
        self.conn.close()


def _read_skip_row(dest, raw, rel, cfg, cached_row):
    """Resume only matching original arrays, saved labels and external hashes."""
    if not dest.exists() or cached_row is None:
        return None
    try:
        with open(dest, "rb") as handle, np.load(handle, allow_pickle=False) as src:
            record = {k: src[k] for k in src.files}
        original = _source_payload(raw)
        if set(record) != set(original) | {"refined_trajectories", "refined_only_valid_mask",
                                                     "refined_source_code", "refined_physics_valid_mask", "refined_gt_ignored_actor_mask"}:
            return None
        if not all(record[k].dtype == v.dtype and record[k].shape == v.shape and record[k].tobytes() == v.tobytes() for k, v in original.items()):
            return None
        if not _npz_candidate_valid(record):
            return None
        if (cached_row["input_sha256"] != _input_fingerprint(raw)
                or cached_row["refined_label_sha256"] != _label_fingerprint(record)):
            return None
        traj = record["refined_trajectories"]
        mask = record["refined_only_valid_mask"].astype(bool)
        gt = np.asarray(raw["ego_agent_future"], np.float32)
        if not np.array_equal(traj[~mask], np.broadcast_to(gt, (7, 80, 3))[~mask]):
            return None
        stationary = _static_from_record(raw, cfg)
        if stationary != bool(cached_row["gt_stationary"]):
            return None
        if int(mask.sum()) != int(cached_row["non_gt_valid_count"]):
            return None
        xy_distance = np.linalg.norm(traj[..., :2] - gt[None, :, :2], axis=-1).mean(-1)
        check_cfg = _relaxed_cfg(cfg) if (record['refined_source_code'] == 3).any() else cfg
        if stationary and cfg.stationary_quota_exempt:
            # GT-reuse is explicitly exempt from minimum ADE and diversity.
            if not (mask.all() and np.array_equal(traj,np.broadcast_to(gt,(7,80,3)))
                    and (record['refined_source_code']==1).all()):
                return None
        elif np.any((xy_distance[mask] < check_cfg.min_non_gt_ade_m - 1e-5)
                    | (xy_distance[mask] > check_cfg.max_non_gt_ade_m + 1e-5)):
            return None
        ids = np.flatnonzero(mask)
        if len(ids) > 1 and not (stationary and cfg.stationary_quota_exempt):
            pair = np.linalg.norm(traj[ids, None, :, :2] - traj[None, ids, :, :2], axis=-1).mean(-1)
            if (pair[np.triu_indices(len(ids), 1)] < check_cfg.diversity_ade_m - 1e-5).any():
                return None
        row = dict(cached_row)
        row["resumed"] = True
        return row
    except (OSError, ValueError, KeyError, TypeError, IndexError, zipfile.BadZipFile, EOFError):
        return None


def _validated_relative_name(entry, root):
    name = entry.get("file") if isinstance(entry, dict) else entry
    if not isinstance(name, str) or not name:
        raise ValueError("manifest entries must be NPZ filenames or objects with a 'file' string")
    rel = Path(name)
    if rel.is_absolute() or ".." in rel.parts or rel.suffix.lower() != ".npz":
        raise ValueError(f"unsafe/non-NPZ path: {name!r}")
    if not (root / rel).resolve().is_relative_to(root):
        raise ValueError(f"input path escapes root: {name!r}")
    return rel


def _run_worker(worker_idx, gpu_id, chunks, args, config_hash, shard_dir, done_queue=None):
    torch.set_num_threads(args.cpu_threads_per_worker)
    device = torch.device("cpu" if gpu_id is None else f"cuda:{gpu_id}")
    if gpu_id is not None:
        torch.cuda.set_device(device)
        print(f"[worker {worker_idx}] {device}: {torch.cuda.get_device_name(device)}", flush=True)
    cfg = _make_cfg(args)
    cfg.check()
    root, out, shard_dir = Path(args.input_root).resolve(), Path(args.output_dir).resolve(), Path(shard_dir)
    resume_db_path = getattr(args, "_resume_db_path", None)
    resume_index = (_DiskResumeIndex(resume_db_path) if resume_db_path and args.skip_current
                    and not args.audit_only else None)
    summary = {
        "worker": worker_idx, "device": str(device), "total": 0, "audited": 0,
        "accepted": 0, "accepted_moving": 0, "accepted_stationary": 0, "all_seven": 0,
        "rejected": 0, "failed": 0, "resumed": 0, "training_ready": 0,
        "gt_proxy_pass": 0, "valid_candidates": 0, "stationary_scenes": 0,
        "mode_valid_counts": {m: 0 for m in MODES}, "failure_candidates": {},
        "pool_failure_candidates": {}, "non_gt_count_histogram": {str(i): 0 for i in range(len(MODES))},
    }
    with (shard_dir / f"worker_{worker_idx:02d}_audit.jsonl").open("w", encoding="utf-8") as writer, \
         (shard_dir / f"worker_{worker_idx:02d}_failed.jsonl").open("w", encoding="utf-8") as error_writer:
        def add_row(row):
            row["config_hash"] = config_hash
            writer.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            writer.flush()  # each saved batch is immediately resumable
            summary["audited"] += 1
            summary[row["status"]] += 1
            if row["status"] == "accepted":
                summary["accepted_stationary" if row["gt_stationary"] else "accepted_moving"] += 1
            summary["all_seven"] += int(row["all_seven_non_gt_valid"])
            summary["resumed"] += int(row.get("resumed", False))
            summary["training_ready"] += int(row["training_ready"])
            summary["gt_proxy_pass"] += int(row["gt_valid"])
            summary["valid_candidates"] += row["valid_count"]
            summary["stationary_scenes"] += int(row["gt_stationary"])
            summary["non_gt_count_histogram"][str(row["non_gt_valid_count"])] += 1
            for idx in row["valid_indices"]:
                summary["mode_valid_counts"][MODES[idx]] += 1
            for reason, ids in row["rejected_reasons"].items():
                summary["failure_candidates"][reason] = summary["failure_candidates"].get(reason, 0) + len(ids)
            for reason, n in row["pool_failure_counts"].items():
                summary["pool_failure_candidates"][reason] = summary["pool_failure_candidates"].get(reason, 0) + n

        def fail_row(rel, exc, raw=None):
            summary["failed"] += 1
            static = _static_from_record(raw, cfg) if raw is not None else None
            error_writer.write(json.dumps({
                **(_reverse_gt_metrics(raw,cfg) if raw is not None else {}),
                "file": str(rel), "status": "failed", "training_ready": False,
                "gt_stationary": static,
                "valid_refined_count": 0 if raw is not None else None,
                "output_npz_saved": raw is not None and (_safe_destination(out, rel)).exists() and not args.audit_only,
                "error": f"{type(exc).__name__}: {exc}",
            }, ensure_ascii=False) + "\n")

        def process(items):
            try:
                rows = _process_batch(items, cfg, device, out, args.audit_only, config_hash)
            except Exception as exc:
                # Split a bad/OOM batch without discarding other scenes. No CPU fallback.
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                if len(items) > 1:
                    middle = len(items) // 2
                    process(items[:middle])
                    process(items[middle:])
                else:
                    rel, raw = items[0]
                    if not args.audit_only:
                        try:
                            _save_unvalidated_fallback(out, rel, raw, cfg, config_hash, exc)
                        except Exception as fallback_exc:
                            fail_row(rel, RuntimeError(f"{exc}; fallback save also failed: {fallback_exc}"), raw)
                        else:
                            fail_row(rel, exc, raw)
                    else:
                        fail_row(rel, exc, raw)
                return
            for row in rows:
                add_row(row)

        # A chunk is fully processed and its NPZs saved before fetching the next.
        # At most args.batch_size decoded NPZ records are live per worker.
        for chunk in chunks:
            batch = []
            for rel, record, read_error in _prefetched_records(chunk, root, args.io_workers):
                summary["total"] += 1
                try:
                    if read_error is not None:
                        raise read_error
                    if resume_index is not None:
                        row = _read_skip_row(_safe_destination(out, rel), record, rel, cfg,
                                             resume_index.get(str(rel)))
                        if row is not None:
                            if batch:
                                process(batch)
                                batch = []
                            add_row(row)
                            continue
                    batch.append((rel, record))
                except Exception as exc:
                    fail_row(rel, exc)
                if len(batch) >= args.batch_size:
                    process(batch)  # _process_batch saves every NPZ atomically here
                    batch = []
                if summary["total"] % args.report_every == 0:
                    print(f"[worker {worker_idx}] processed={summary['total']} "
                          f"accepted={summary['accepted']} rejected={summary['rejected']} "
                          f"failed={summary['failed']}", flush=True)
            if batch:
                process(batch)
            # Reports are also flushed per chunk, so a crash loses no completed
            # chunk's audit lines. NPZ outputs are already on disk at this point.
            writer.flush()
            error_writer.flush()
            if done_queue is not None:
                done_queue.put(worker_idx)
    if resume_index is not None:
        resume_index.close()
    _atomic_json(shard_dir / f"worker_{worker_idx:02d}_summary.json", summary)
    print(f"[worker {worker_idx}] FINISHED accepted={summary['accepted']} rejected={summary['rejected']} failed={summary['failed']}", flush=True)


def _worker_chunk_stream(queue):
    while True:
        chunk = queue.get()
        if chunk is None:
            return
        yield chunk


def _run_queued_worker(worker_idx, gpu_id, queue, done_queue, args, config_hash, shard_dir):
    _run_worker(worker_idx, gpu_id, _worker_chunk_stream(queue), args, config_hash,
                shard_dir, done_queue=done_queue)


def _iter_manifest_entries(path, read_size=65536):
    """Stream a JSON array without json.load/read_text or optional ijson."""
    if Path(path).suffix.lower() in (".jsonl", ".txt"):
        with Path(path).open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line) if Path(path).suffix.lower()==".jsonl" else line.strip()
        return
    decoder = json.JSONDecoder()
    with Path(path).open("r", encoding="utf-8") as source:
        buffer, offset, eof = "", 0, False

        def peek():
            nonlocal buffer, offset, eof
            while True:
                while offset < len(buffer) and buffer[offset].isspace():
                    offset += 1
                if offset < len(buffer):
                    return buffer[offset]
                if eof:
                    return None
                next_text = source.read(read_size)
                buffer, offset = buffer[offset:] + next_text, 0
                eof = not bool(next_text)

        if peek() != "[":
            raise ValueError("JSON manifest must be an array")
        offset += 1
        if peek() == "]":
            raise ValueError("JSON manifest must be a nonempty list")
        while True:
            while True:
                try:
                    entry, offset = decoder.raw_decode(buffer, offset)
                    break
                except json.JSONDecodeError as exc:
                    if eof:
                        raise ValueError(f"invalid JSON manifest: {exc}") from exc
                    # Discard already-consumed input, keeping the partial item.
                    next_text = source.read(read_size)
                    buffer, offset = buffer[offset:] + next_text, 0
                    eof = not bool(next_text)
            yield entry
            sep = peek()
            if sep == "]":
                offset += 1
                if peek() is not None:
                    raise ValueError("unexpected content after JSON manifest array")
                return
            if sep != ",":
                raise ValueError("JSON manifest entries must be separated by commas")
            offset += 1
            if peek() in (None, "]"):
                raise ValueError("JSON manifest must not have a trailing comma")


def _iter_unique_names(manifest, root, out):
    """Stream and deduplicate paths with a temporary on-disk SQLite set."""
    with tempfile.TemporaryDirectory(prefix=".manifest_names_", dir=out) as working_dir:
        conn = sqlite3.connect(Path(working_dir) / "unique.sqlite3")
        try:
            conn.execute("PRAGMA journal_mode=OFF")
            conn.execute("CREATE TABLE seen (path TEXT PRIMARY KEY)")
            found = 0
            with conn:
                for entry in _iter_manifest_entries(manifest):
                    rel = _validated_relative_name(entry, root)
                    key = str((root / rel).resolve())
                    if conn.execute("INSERT OR IGNORE INTO seen VALUES (?)", (key,)).rowcount:
                        found += 1
                        yield rel
            if found == 0:
                raise ValueError("JSON manifest must contain at least one valid NPZ path")
        finally:
            conn.close()


def _iter_name_chunks(names, chunk_size):
    chunk = []
    for rel in names:
        chunk.append(rel)
        if len(chunk) >= chunk_size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def _dispatch_gpu_chunks(chunks, devices, args, config_hash, shard_dir):
    """One bounded in-flight chunk per worker, CPU or GPU; no massive task queue."""
    ctx = get_context("spawn")
    queues = [ctx.Queue(maxsize=1) for _ in devices]
    done_queue = ctx.Queue()
    workers = []
    try:
        for idx, gpu in enumerate(devices):
            process = ctx.Process(target=_run_queued_worker,
                                  args=(idx, gpu, queues[idx], done_queue, args, config_hash, shard_dir))
            process.start()
            workers.append(process)
        idle = set(range(len(workers)))
        pending = 0
        preferred = 0

        def get_completed():
            while True:
                try:
                    worker_id = done_queue.get(timeout=0.5)
                    if worker_id not in range(len(workers)) or worker_id in idle:
                        raise RuntimeError(f"invalid worker completion: {worker_id}")
                    return worker_id
                except Empty:
                    dead = [(i, p.exitcode) for i, p in enumerate(workers)
                            if p.exitcode is not None and p.exitcode != 0]
                    if dead:
                        raise RuntimeError(f"workers failed: {dead}; saved NPZs remain on disk")

        for chunk in chunks:
            if not idle:
                idx = get_completed()
                idle.add(idx)
                pending -= 1
            idx = min(idle, key=lambda x: (x - preferred) % len(workers))
            preferred = (idx + 1) % len(workers)
            queues[idx].put(chunk)
            idle.remove(idx)
            pending += 1
        while pending:
            idx = get_completed()
            idle.add(idx)
            pending -= 1
        for q in queues:
            q.put(None)
        bad = []
        for i, process in enumerate(workers):
            process.join()
            if process.exitcode != 0:
                bad.append((i, process.exitcode))
        if bad:
            raise RuntimeError(f"workers failed: {bad}; saved NPZs remain on disk")
    except BaseException:
        for p in workers:
            if p.is_alive():
                p.terminate()
        for p in workers:
            p.join(timeout=5)
        raise
    finally:
        for q in queues:
            q.close()
        done_queue.close()


def _merge_worker_shards(shard_dir, out, num_workers, config_hash, cfg, args):
    """Stream reports/manifest; output filename aliases preserve V9 consumers."""
    out, shard_dir = Path(out), Path(shard_dir)
    # Explicit CLI path is interpreted relative to the current working directory.
    # Default remains under output-dir for backwards-compatible invocations.
    under3_path = (Path(args.under_three_json_path).expanduser().resolve()
                   if args.under_three_json_path else (out / "refine_nonstationary_under_3.json").resolve())
    merged = {
        "version": VERSION, "config_hash": config_hash, "config": asdict(cfg), "workers": num_workers,
        "note": "NPZ sampled surrogate only; not native PLUTO/PDM/nuPlan certification",
        "validation_policy": "gt_distance_dynamics_collision_with_explicit_GT_actor_exemption" if cfg.ignore_gt_colliding_actors else "gt_distance_dynamics_collision_diversity", "map_audit": "not_required",
        "audit_only": args.audit_only, "required_non_gt_count": cfg.min_valid_modes,
        "target_non_gt_count": cfg.target_non_gt_modes, "all_seven_non_gt_valid_scenes": 0,
        "stationary_quota_exempt": cfg.stationary_quota_exempt, "total_input_scenes": 0, "total_audited": 0,
        "accepted_moving_scenes": 0, "accepted_stationary_scenes": 0,
        "accepted_scenes": 0, "rejected_scenes": 0, "failed_files": 0, "training_ready_scenes": 0,
        "gt_proxy_pass_scenes": 0, "resumed_scenes": 0, "total_valid_candidates": 0,
        "stationary_scenes": 0, "per_mode_valid_counts": {m: 0 for m in MODES},
        "failure_candidate_counts": {}, "pool_failure_candidate_counts": {},
        "non_gt_count_histogram": {str(i): 0 for i in range(len(MODES))},
        "nonstationary_under_three_count": 0,
        "nonstationary_under_three_histogram": {str(i): 0 for i in range(UNDER_THREE_THRESHOLD)},
        "nonstationary_under_three_json": str(under3_path),
        "reverse_trajectory_json": str(_reverse_manifest_path(args)),
        "reverse_trajectory_scenes": 0,
        "hard_rejection_flags": list(HARD_FLAGS),
        "advisory_flags": ["actor_future_uncertain", "raw_GT_actor_collision_exempted"],
    }
    for worker in range(num_workers):
        row = json.loads((shard_dir / f"worker_{worker:02d}_summary.json").read_text())
        for target, source in (
            ("total_input_scenes", "total"), ("total_audited", "audited"), ("accepted_scenes", "accepted"),
            ("accepted_moving_scenes", "accepted_moving"), ("accepted_stationary_scenes", "accepted_stationary"),
            ("all_seven_non_gt_valid_scenes", "all_seven"),
            ("rejected_scenes", "rejected"), ("failed_files", "failed"), ("training_ready_scenes", "training_ready"),
            ("gt_proxy_pass_scenes", "gt_proxy_pass"), ("resumed_scenes", "resumed"),
            ("total_valid_candidates", "valid_candidates"), ("stationary_scenes", "stationary_scenes"),
        ):
            merged[target] += row[source]
        for target, source in (
            ("per_mode_valid_counts", "mode_valid_counts"), ("failure_candidate_counts", "failure_candidates"),
            ("pool_failure_candidate_counts", "pool_failure_candidates"), ("non_gt_count_histogram", "non_gt_count_histogram"),
        ):
            for key, value in row[source].items():
                merged[target][key] = merged[target].get(key, 0) + value
    total = merged["total_input_scenes"]
    merged["processed_output_scenes"] = merged["total_audited"]
    merged["all_scenes_have_saved_output"] = (total>0 and merged["failed_files"]==0 and
                                               merged["total_audited"]==total and not args.audit_only)
    merged["accepted_rate"] = merged["accepted_scenes"] / max(1, total)
    merged["gt_proxy_pass_rate"] = merged["gt_proxy_pass_scenes"] / max(1, merged["total_audited"])
    merged["all_input_scenes_met_quota"] = total > 0 and merged["accepted_scenes"] == total
    merged["all_training_manifest_entries_met_quota"] = True  # independently asserted below
    merged["manifest_root"] = str(Path(args.input_root if args.audit_only else args.output_dir).resolve())
    merged["training_manifest"] = "valid_scene_manifest.json"
    merged["min_accepted_non_gt_count"] = None
    merged["min_accepted_moving_non_gt_count"] = None
    with _atomic_text(out / "refine_audit_report.jsonl") as audit, \
         _atomic_text(out / "refine_failed.jsonl") as failed, \
         _atomic_text(out / "valid_scene_manifest.json") as manifest, \
         _atomic_text(out / "rejected_scenes.json") as rejected, \
         _atomic_text(out / "audit_valid_scene_manifest.json") as audit_manifest, \
         _atomic_text(under3_path) as under3, \
         _atomic_text(_reverse_manifest_path(args)) as reverse_out:
        manifest.write("[\n")
        rejected.write("[\n")
        audit_manifest.write("[\n")
        under3.write("[\n")
        reverse_out.write("[\n")
        first_manifest = first_rejected = first_audit = first_under3 = first_reverse = True
        for worker in range(num_workers):
            with (shard_dir / f"worker_{worker:02d}_audit.jsonl").open(encoding="utf-8") as source:
                for line in source:
                    audit.write(line)
                    row = json.loads(line)
                    if row.get('has_reverse'):
                        if not first_reverse:reverse_out.write(',\n')
                        reverse_out.write('  '+json.dumps(row['file'],ensure_ascii=False))
                        first_reverse=False
                        merged['reverse_trajectory_scenes']+=1
                    if not row["gt_stationary"] and row["non_gt_valid_count"] < UNDER_THREE_THRESHOLD:
                        merged["nonstationary_under_three_count"] += 1
                        count_key = str(row["non_gt_valid_count"])
                        merged["nonstationary_under_three_histogram"][count_key] += 1
                        if not first_under3:
                            under3.write(",\n")
                        under3.write("  " + json.dumps(row["file"], ensure_ascii=False))
                        first_under3 = False
                    if row["status"] == "accepted":
                        if (row["non_gt_valid_count"] < cfg.min_valid_modes
                            and not (row["stationary_quota_exempt"] and row["valid_indices"] == [0])):
                            raise RuntimeError("quota invariant violated while building manifest")
                        minimum = merged["min_accepted_non_gt_count"]
                        merged["min_accepted_non_gt_count"] = min(minimum, row["non_gt_valid_count"]) if minimum is not None else row["non_gt_valid_count"]
                        if not row["gt_stationary"]:
                            previous = merged["min_accepted_moving_non_gt_count"]
                            merged["min_accepted_moving_non_gt_count"] = min(previous, row["non_gt_valid_count"]) if previous is not None else row["non_gt_valid_count"]
                        entry = {k: row[k] for k in ("file", "valid_indices", "best_idx", "non_gt_valid_count", "required_non_gt_count", "training_ready", "audit_only", "gt_stationary", "stationary_quota_exempt", "target_non_gt_count", "target_non_gt_met", "all_seven_non_gt_valid")}
                        if not first_audit:
                            audit_manifest.write(",\n")
                        audit_manifest.write(json.dumps(entry, ensure_ascii=False))
                        first_audit = False
                        if row["training_ready"]:
                            if not first_manifest:
                                manifest.write(",\n")
                            manifest.write(json.dumps(entry, ensure_ascii=False))
                            first_manifest = False
                    else:
                        if not first_rejected:
                            rejected.write(",\n")
                        rejected.write(json.dumps(row, ensure_ascii=False))
                        first_rejected = False
            with (shard_dir / f"worker_{worker:02d}_failed.jsonl").open(encoding="utf-8") as source:
                for line in source:
                    failed.write(line)
                    failure = json.loads(line)
                    if failure.get('has_reverse'):
                        if not first_reverse:reverse_out.write(',\n')
                        reverse_out.write('  '+json.dumps(failure['file'],ensure_ascii=False))
                        first_reverse=False
                        merged['reverse_trajectory_scenes']+=1
                    # Engine failures after a readable nonstationary NPZ are
                    # separately counted as unvalidated (NOT proved infeasible).
                    if failure.get("gt_stationary") is False:
                        merged["nonstationary_under_three_count"] += 1
                        merged["nonstationary_under_three_histogram"]["0"] += 1
                        if not first_under3:
                            under3.write(",\n")
                        under3.write("  " + json.dumps(failure["file"], ensure_ascii=False))
                        first_under3 = False
                    if not first_rejected:
                        rejected.write(",\n")
                    rejected.write(line.strip())
                    first_rejected = False
        manifest.write("\n]\n")
        rejected.write("\n]\n")
        audit_manifest.write("\n]\n")
        under3.write("\n]\n")
        reverse_out.write("\n]\n")
    # All successfully processed scenes are also listed here, including genuine
    # zero-valid moving fallbacks. Do not mistake this for a certified-valid manifest.
    with _atomic_text(out / "processed_scene_manifest.json") as complete:
        complete.write("[\n")
        first=True
        for worker in range(num_workers):
            with (shard_dir / f"worker_{worker:02d}_audit.jsonl").open(encoding="utf-8") as src:
                for line in src:
                    row=json.loads(line)
                    if not first:complete.write(",\n")
                    complete.write(json.dumps({k:row.get(k) for k in (
                        "file","status","training_ready","refinement_status",
                        "non_gt_valid_count","distinct_non_gt_count","gt_valid",
                        "stationary_gt_reused")},ensure_ascii=False))
                    first=False
        complete.write("\n]\n")
    # Small aliases; primary manifest/report identity and contents remain exact.
    with _atomic_text(out / "refined_valid_scene_manifest.json") as alias:
        with (out / "valid_scene_manifest.json").open(encoding="utf-8") as source:
            for line in source:
                alias.write(line)
    _atomic_json(out / "summary.json", merged)
    _atomic_json(out / "refine_global_stats.json", merged)
    return merged


def _reverse_manifest_path(args):
    return (Path(args.reverse_json_path).expanduser().resolve() if args.reverse_json_path
            else (Path(args.output_dir).resolve() / 'reverse_trajectory_scenes.json'))


def _scan_reverse_only(args):
    """Generate reverse filename list without computing/saving refinement labels."""
    cfg=_make_cfg(args)
    cfg.check()
    root=Path(args.input_root).expanduser().resolve()
    out=Path(args.output_dir).expanduser().resolve()
    if not root.is_dir():
        raise ValueError('input root must exist')
    out.mkdir(parents=True,exist_ok=True)
    target=_reverse_manifest_path(args)
    reserved={Path(args.json_file).expanduser().resolve()}
    if target in reserved or target.suffix.lower()!='.json':
        raise ValueError('invalid reverse JSON path / cannot overwrite input manifest')
    counted=0; reversed_count=0; unreadable=0
    with _atomic_text(target) as f:
        f.write('[\n')
        first=True
        for rel in _iter_unique_names(args.json_file,root,out):
            counted+=1
            try:
                with np.load(root/rel,allow_pickle=False) as z:
                    item={'ego_agent_future':z['ego_agent_future'],
                          'ego_current_state':z['ego_current_state']}
                metrics=_reverse_gt_metrics(item,cfg)
            except (ValueError,KeyError,OSError,zipfile.BadZipFile) as exc:
                unreadable+=1
                print(f'[reverse-scan] invalid {rel}: {exc}',file=sys.stderr)
                continue
            if metrics['has_reverse']:
                if not first:f.write(',\n')
                f.write('  '+json.dumps(str(rel),ensure_ascii=False))
                first=False
                reversed_count+=1
        f.write('\n]\n')
    report={'reverse_only':True,'total_input_scenes':counted,'reverse_trajectory_scenes':reversed_count,
            'unreadable_scenes':unreadable,'reverse_trajectory_json':str(target),
            'reverse_min_distance_m':cfg.reverse_min_distance_m,'reverse_min_frames':cfg.reverse_min_frames}
    _atomic_json(out/'reverse_scan_summary.json',report)
    print('REVERSE SCAN:',json.dumps(report,ensure_ascii=False),flush=True)
    return report


def run(args):
    if args.reverse_only:
        return _scan_reverse_only(args)
    cfg = _make_cfg(args)
    cfg.check()
    if args.io_workers < 0:
        raise ValueError("--io-workers must be nonnegative")
    if args.load_chunk_size < 1:
        raise ValueError("--load-chunk-size must be positive")
    if args.batch_size < 1 or args.cpu_threads_per_worker < 1 or args.report_every < 1 or args.cpu_workers < 1:
        raise ValueError("batch size, CPU workers/threads and report interval must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA required but unavailable. Explicitly choose --device cpu for a smoke test.")
    visible = torch.cuda.device_count() if args.device == "cuda" else 0
    if args.device == "cpu":
        if args.gpus not in ("all", ""):
            raise ValueError("--gpus is only meaningful with --device cuda")
        # On CPU, use multiple independent processes to parallelize trajectory generation and I/O. Each
        # process keeps only its current batch; manifest remains streamed.
        devices = [None] * args.cpu_workers
    elif args.gpus == "all":
        devices = list(range(visible))
    else:
        devices = [int(s.strip()) for s in args.gpus.split(",") if s.strip()]
    if not devices or (args.device == "cuda" and len(devices) != len(set(devices))):
        raise ValueError("select at least one device; CUDA device indices must be unique")
    if args.device == "cuda" and (min(devices) < 0 or max(devices) >= visible):
        raise ValueError(f"GPU indices must be visible ordinals in [0,{visible - 1}]")
    root, out = Path(args.input_root).resolve(), Path(args.output_dir).resolve()
    if not root.is_dir():
        raise ValueError("input root must be an existing directory")
    if root == out and not args.allow_inplace:
        raise ValueError("input/output directories must differ; --allow-inplace is discouraged")
    # Guard the user-selected failure-list output against accidental overwrites.
    under3_path = (Path(args.under_three_json_path).expanduser().resolve()
                   if args.under_three_json_path else (out / "refine_nonstationary_under_3.json").resolve())
    if under3_path.suffix.lower() != ".json":
        raise ValueError("--under-three-json-path must point to a .json file")
    reserved = {Path(args.json_file).expanduser().resolve()}
    reserved.update((out / filename).resolve() for filename in (
        "summary.json", "refine_global_stats.json", "rejected_scenes.json",
        "valid_scene_manifest.json", "audit_valid_scene_manifest.json",
        "refined_valid_scene_manifest.json"))
    if under3_path in reserved:
        raise ValueError("--under-three-json-path must not overwrite an input manifest or another output report")
    reverse_path=_reverse_manifest_path(args)
    if reverse_path.suffix.lower()!='.json' or reverse_path in reserved or reverse_path == under3_path:
        raise ValueError("--reverse-json-path must be a distinct .json path outside reserved outputs")
    # Do NOT materialize JSON manifests or NPZ records for the entire dataset.
    # The manifest is decoded incrementally, paths are deduplicated on disk, and
    # every worker saves each completed batch immediately.
    code_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    config_hash = hashlib.sha256((VERSION + code_hash + str(root) + json.dumps(asdict(cfg), sort_keys=True)).encode()).hexdigest()[:24]
    out.mkdir(parents=True, exist_ok=True)
    shard_dir = out / "refine_worker_shards"
    shard_dir.mkdir(exist_ok=True)
    args._resume_db_path = (_prepare_resume_index(out, shard_dir, config_hash)
                            if args.skip_current and not args.audit_only else None)
    chunks = _iter_name_chunks(_iter_unique_names(args.json_file, root, out), args.load_chunk_size)
    print(f"Streaming manifest={args.json_file}, devices={devices}, "
          f"load_chunk_size={args.load_chunk_size}, batch/device={args.batch_size}, "
          f"required_non_gt={cfg.min_valid_modes}", flush=True)
    if len(devices) == 1:
        _run_worker(0, devices[0], chunks, args, config_hash, shard_dir)
    else:
        _dispatch_gpu_chunks(chunks, devices, args, config_hash, shard_dir)
    report = _merge_worker_shards(shard_dir, out, len(devices), config_hash, cfg, args)
    print("DONE:", json.dumps({k: report[k] for k in (
        "total_input_scenes", "accepted_scenes", "rejected_scenes", "failed_files",
        "resumed_scenes", "all_input_scenes_met_quota", "nonstationary_under_three_count")}, ensure_ascii=False), flush=True)
    return report


def main(argv=None):
    p = build_parser()
    args = p.parse_args(argv)
    try:
        report = run(args)
    except (ValueError, RuntimeError, OSError) as exc:
        p.exit(1, f"ERROR: {exc}\n")
    if args.reverse_only:
        return 1 if report['unreadable_scenes'] else 0
    if report["failed_files"]:
        print("ERROR: input/engine failures; see refine_failed.jsonl", file=sys.stderr)
        return 1
    if args.require_all_quota and not report["all_input_scenes_met_quota"]:
        path = report["nonstationary_under_three_json"]
        print(f"QUOTA FAILED: one or more scenes did not meet quota. See {path}, rejected_scenes.json and summary.json.", file=sys.stderr)
        return 2
    return 0


def _prepare_resume_index(out, shard_dir, config_hash):
    """Merge complete checkpoint lines even when the previous run never finished.

    Reuse the persistent disk index across repeated interruptions. Build before
    opening current worker logs, and retain prior rows not reached on this run.
    Every row is bound to code/config/source/label hashes; resume verifies bytes.
    """
    db_path=shard_dir/'.resume_index.sqlite3'
    conn=sqlite3.connect(db_path)
    try:
        conn.execute('PRAGMA journal_mode=WAL')
        conn.execute('CREATE TABLE IF NOT EXISTS existing (filename TEXT PRIMARY KEY, row_json TEXT NOT NULL)')
        conn.execute('CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
        previous=conn.execute("SELECT value FROM meta WHERE key='config_hash'").fetchone()
        if not previous or previous[0]!=config_hash:
            conn.execute('DELETE FROM existing')
        conn.execute("INSERT OR REPLACE INTO meta VALUES ('config_hash',?)",(config_hash,))
        sources=[out/'refine_audit_report.jsonl',*sorted(shard_dir.glob('worker_*_audit.jsonl'))]
        for path in sources:
            if not path.exists():continue
            with path.open(encoding='utf-8') as f:
                for line in f:
                    try:row=json.loads(line)
                    except json.JSONDecodeError:continue # incomplete crash-tail isn't committed
                    if (row.get('config_hash')!=config_hash or row.get('audit_only')
                        or not row.get('input_sha256') or not row.get('refined_label_sha256')):continue
                    conn.execute('INSERT OR REPLACE INTO existing VALUES (?,?)',
                                 (row['file'],json.dumps(row,ensure_ascii=False,allow_nan=False)))
        conn.commit()
    finally:conn.close()
    return str(db_path)


def _prefetched_records(paths, root, workers):
    """Small bounded read-ahead; never load a manifest/chunk of arrays at once."""
    def load(rel):
        try:return rel,_read_npz_checked(root/rel),None
        except Exception as exc:return rel,None,exc
    if workers<=0:
        for rel in paths:yield load(rel)
        return
    from collections import deque
    stream=iter(paths)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        pending=deque()
        for _ in range(workers*2):
            rel=next(stream,None)
            if rel is None:break
            pending.append(executor.submit(load,rel))
        while pending:
            yield pending.popleft().result()
            rel=next(stream,None)
            if rel is not None:pending.append(executor.submit(load,rel))


_read_npz_checked = _read_npz

import math
import torch

def tube_context(values,cfg):
    """Compute per-scene GT-colliding actor IDs, retaining a raw audit trail.

    Only a specific actor is exempt: any actor whose swept OBB overlaps original
    GT at least once in [0,8] seconds. Every other actor remains fully active.
    The original NPZ and the raw actor history/future are never modified.
    This is an explicit *relative-to-GT* collision policy, not certification.
    """
    actors=_tube_prepare_actors(values,cfg)
    swept=_swept_actors(actors,cfg.swept_substeps)
    gt=values['ego_agent_future'][:,None]
    gt_sweep=_swept_poses(gt,cfg.swept_substeps)
    hit=_sat_collision(gt_sweep,swept,cfg)[:,0]
    ignored=hit.any(dim=1) & actors['valid'].any(dim=1)
    raw_gt_has_collision=ignored.any(-1)
    if cfg.ignore_gt_colliding_actors and ignored.any():
        actors=dict(actors)
        actors['valid']=actors['valid'] & ~ignored[:,None,:]
        swept=dict(swept)
        swept['valid']=swept['valid'] & ~ignored[:,None,:]
    # V20 exact broad phase. Every candidate that reaches SAT passed gt_shape,
    # i.e. its rear axle is within max_gt_xy_deviation_m of GT at every sample
    # (and by convexity at every sweep sample). Its centre is then within
    # dev + 2*rear_axle_to_center of GT's centre, so an actor whose bounding
    # circle never comes within that reach cannot be hit by ANY valid candidate.
    pose=gt_sweep[:,0]
    center=pose[...,:2]+cfg.rear_axle_to_center*torch.stack((pose[...,2].cos(),pose[...,2].sin()),-1)
    distance=(swept['pos']-center[:,:,None]).norm(dim=-1)
    ego_radius=math.hypot(cfg.ego_length/2+cfg.obstacle_margin,cfg.ego_width/2+cfg.obstacle_margin)
    actor_radius=.5*torch.hypot(swept['length'],swept['width'])[:,None]+1.5*swept['uncertainty']
    reach=(cfg.max_gt_xy_deviation_m+2*cfg.rear_axle_to_center+ego_radius
           +cfg.actor_cull_margin_m+cfg.numerical_geometry_tol)+actor_radius
    reachable=((distance<=reach)&swept['valid']).any(1)
    actors=dict(actors);swept=dict(swept)
    actors['valid']=actors['valid']&reachable[:,None,:]
    swept['valid']=swept['valid']&reachable[:,None,:]
    return {'actors':actors,'actors_swept':swept,
            'raw_gt_colliding_actor_mask':ignored,
            'raw_gt_has_collision':raw_gt_has_collision}


def _active_scene_actors(swept, scene):
    """Trim padded/exempt actor slots before the costly SAT kernels."""
    actors={k:v[scene:scene+1] for k,v in swept.items()}
    active=actors['valid'][0].any(dim=0)
    if bool(active.all()):
        return actors
    if bool((~active).all()):
        return None
    out={}
    for k,v in actors.items():
        if k in ('pos',): out[k]=v[:,:,active,:]
        elif k in ('yaw','valid','uncertainty'):out[k]=v[:,:,active]
        elif k in ('length','width'):out[k]=v[:,active]
        else:out[k]=v
    return out


def tube_validate(pred,values,cfg,context,deduplicate=False,is_gt=None,full_collision=False):
    """No map inference. Hard constraints are kinematics, swept OBB collision,
    bounded distance to GT and pairwise diversity. Reverse uses signed motion.
    This independently checks stored poses, never trusts rollout controls.
    """
    B,K,T,_=pred.shape;gt=values['ego_agent_future'];ego=values['ego_current_state']
    if is_gt is None:is_gt=torch.zeros((B,K),device=pred.device,dtype=torch.bool)
    finite=torch.isfinite(pred).all(dim=(-1,-2))
    safe=torch.where(finite[...,None,None],pred,gt[:,None]);xy,yaw=safe[...,:2],safe[...,2]
    step=torch.diff(xy,dim=2,prepend=torch.zeros_like(xy[:,:,:1]));dist=step.norm(dim=-1)
    prev_yaw=torch.cat((torch.zeros_like(yaw[...,:1]),yaw[...,:-1]),-1)
    dyaw=_wrap(yaw-prev_yaw);mid=prev_yaw+.5*dyaw
    forward=torch.stack((mid.cos(),mid.sin()),-1)
    signed=(step*forward).sum(-1)/cfg.dt
    direction=torch.where(signed<0,-torch.ones_like(signed),torch.ones_like(signed))
    speed=dist/cfg.dt;signed_speed=direction*speed
    initial=ego[:,4,None,None].expand(B,K,1)
    acceleration=torch.diff(torch.cat((initial,signed_speed),-1),dim=-1)/cfg.dt
    jerk=torch.diff(torch.cat((ego[:,6,None,None].expand_as(initial),acceleration),-1),dim=-1)/cfg.dt
    course=torch.atan2(step[...,1],step[...,0]);travel_yaw=mid+torch.where(signed<0,torch.pi,0.)
    heading=torch.where(speed>.5,_wrap(course-travel_yaw).abs(),torch.zeros_like(speed))
    yr=torch.where(speed>.3,dyaw.abs()/cfg.dt,torch.zeros_like(speed))
    lateral=speed*yr
    observed=speed>.05
    steering=torch.where(observed,torch.atan(cfg.wheelbase*dyaw/(direction*dist.clamp_min(1e-6))),torch.zeros_like(speed))
    init_steer, _ = _effective_initial_steering(values, cfg)
    previous_steer=torch.cat((init_steer[:,None,None].expand_as(initial),steering[...,:-1]),-1)
    previous_observed=torch.cat((initial.abs()>.05,observed[...,:-1]),-1)
    steering_rate=torch.where(observed&previous_observed,(steering-previous_steer).abs()/cfg.dt,torch.zeros_like(speed))
    error=(xy-gt[:,None,:,:2]).norm(dim=-1);ade=error.mean(-1)
    moving=torch.diff(gt[...,:2],dim=1,prepend=torch.zeros_like(gt[:,:1,:2])).norm(dim=-1)/cfg.dt>.3
    shape=((error.amax(-1)<=cfg.max_gt_xy_deviation_m+1e-4)&(error[...,-1]<=cfg.max_gt_final_deviation_m+1e-4)
           &(ade<=cfg.max_non_gt_ade_m+1e-5)&((_wrap(yaw-gt[:,None,:,2]).abs()<=cfg.max_gt_heading_deviation_rad+1e-5)|~moving[:,None]).all(-1))
    # Allow an initially out-of-range measured steering angle to recover at
    # exactly the same slew-rate limit; do not globally increase the limit.
    t_index = (torch.arange(T, device=pred.device, dtype=pred.dtype) + .5) * cfg.dt
    steer_envelope = torch.maximum(steering.new_full((B,T),cfg.max_steering_rad),
                                   (init_steer.abs()[:,None] - cfg.max_steering_rate_radps*t_index[None]).clamp_min(0))
    # The first pose implies midpoint steering. Recovering from an initially
    # over-limit angle to the allowed limit gives the mean of both angles.
    steer_envelope[:,0] = torch.maximum(steer_envelope[:,0],
                                         .5*(init_steer.abs()+cfg.max_steering_rad))
    checks={
        'nonfinite':~finite,
        'gt_slot_mismatch':is_gt&~(safe==gt[:,None]).all(dim=(-1,-2)),
        'kin_acceleration':acceleration.amax(-1)>cfg.max_accel+cfg.numerical_accel_tol,
        'kin_deceleration':acceleration.amin(-1)<-cfg.max_decel-cfg.numerical_accel_tol,
        'kin_jerk':jerk.abs().amax(-1)>cfg.max_jerk+cfg.numerical_jerk_tol,
        'kin_speed':speed.amax(-1)>cfg.max_speed+cfg.speed_tolerance,
        'kin_reverse_speed':(-signed_speed).amax(-1)>cfg.max_reverse_speed_mps+cfg.speed_tolerance,
        'kin_heading':heading.amax(-1)>cfg.heading_tolerance_rad,
        'kin_yaw_rate':yr.amax(-1)>cfg.max_yaw_rate_radps,
        'kin_lateral_acceleration':lateral.amax(-1)>cfg.max_lateral_accel_mps2,
        'kin_steering':(steering.abs()>steer_envelope[:,None]+.01).any(-1),
        'kin_steering_rate':steering_rate.amax(-1)>cfg.max_steering_rate_radps+.03,
        'kin_stationary_rotation':((speed<=.05)&(dyaw.abs()>.01)).any(-1),
        'gt_shape':~shape,
        'non_gt_too_close':~is_gt&(ade<cfg.min_non_gt_ade_m-1e-5),
        # Lateral comfort relative to GT: if GT itself turns hard, allow 15% more.
        'comfort_lateral':lateral.amax(-1)>(1.15*_peak_lateral_accel(gt,cfg)).clamp_min(
            cfg.comfort_lateral_accel_mps2)[:,None]+1e-4,
    }
    valid=~torch.stack(list(checks.values()),-1).any(-1)
    weave=torch.zeros((B,K),device=pred.device,dtype=pred.dtype)
    collision=torch.zeros((B,K),device=pred.device,dtype=torch.bool)
    gt_full=torch.cat((gt.new_zeros(B,1,3),gt),1)
    for b in range(B):
        ids=(torch.ones_like(valid[b]) if full_collision else valid[b]).nonzero().flatten()
        if not len(ids):continue
        # Cheap smoothness gate before the expensive swept SAT.
        weave[b,ids]=_lateral_weave(_frenet_lateral(xy[b,ids],gt_full[b]))
        if not full_collision:
            ids=ids[weave[b,ids]<=cfg.max_weave_m+1e-6]
            if not len(ids):continue
        actors=_active_scene_actors(context['actors_swept'],b)
        if actors is None:continue
        for start in range(0,len(ids),cfg.candidate_chunk):
            subset=ids[start:start+cfg.candidate_chunk]
            hit=_sat_collision(_swept_poses(safe[b:b+1,subset],cfg.swept_substeps),actors,cfg)
            collision[b,subset]=hit[0].any(dim=(-1,-2))
    checks['smooth_weave']=~is_gt&(weave>cfg.max_weave_m+1e-6);valid&=~checks['smooth_weave']
    checks['collision']=collision;valid &= ~collision
    duplicate=torch.zeros_like(valid);min_pair=ade.new_full((B,K),float('inf'))
    if deduplicate:
        for i in range(1,K):
            d=(xy[:,i:i+1]-xy[:,:i]).norm(dim=-1).mean(-1)
            earlier=valid[:,:i]&~is_gt[:,:i]
            minimum=d.masked_fill(~earlier,torch.inf).amin(-1);min_pair[:,i]=minimum
            duplicate[:,i]=~is_gt[:,i]&(minimum<cfg.diversity_ade_m-1e-5);valid[:,i]&=~duplicate[:,i]
    checks['duplicate']=duplicate
    # V20 score: closeness + comfort + smoothness (weave, steering activity).
    score=(-.12*ade-.06*acceleration.abs().mean(-1)-.015*jerk.abs().mean(-1)-.03*lateral.mean(-1)
           -1.*weave-.25*steering_rate.mean(-1)-.1*steering.abs().mean(-1))
    score=torch.where(finite&torch.isfinite(score),score,torch.full_like(score,-1e5))
    metrics={'ade_m':ade,'max_deviation_m':error.amax(-1),'final_deviation_m':error[...,-1],
             'max_accel':acceleration.amax(-1),'min_accel':acceleration.amin(-1),'max_jerk':jerk.abs().amax(-1),
             'max_speed':speed.amax(-1),'max_heading_error':heading.amax(-1),'max_yaw_rate':yr.amax(-1),
             'max_lateral_accel':lateral.amax(-1),'max_steering':steering.abs().amax(-1),'max_steering_rate':steering_rate.amax(-1),
             'weave_m':weave,
             'min_pair_ade_m':torch.where(torch.isfinite(min_pair),min_pair,torch.full_like(min_pair,-1.))}
    return valid,score,metrics,checks


def _peak_lateral_accel(traj,cfg):
    """Same finite-difference lateral acceleration as tube_validate, for GT [B,T,3]."""
    xy,yaw=traj[...,:2],traj[...,2]
    step=torch.diff(xy,dim=-2,prepend=torch.zeros_like(xy[...,:1,:]))
    previous=torch.cat((torch.zeros_like(yaw[...,:1]),yaw[...,:-1]),-1)
    speed=step.norm(dim=-1)/cfg.dt
    yaw_rate=torch.where(speed>.3,_wrap(yaw-previous).abs()/cfg.dt,torch.zeros_like(speed))
    return (speed*yaw_rate).amax(-1)


def _frenet_lateral(xy,gt_full):
    """Signed lateral offset of xy [N,T,2] from the GT polyline gt_full [T+1,3]
    (origin included), using the nearest GT vertex and its heading normal."""
    g=gt_full[:,:2]
    d2=xy.pow(2).sum(-1)[...,None]+g.pow(2).sum(-1)[None,None]-2*(xy@g.T)
    nearest=gt_full[d2.argmin(-1)]
    normal=torch.stack((-nearest[...,2].sin(),nearest[...,2].cos()),-1)
    return ((xy-nearest[...,:2])*normal).sum(-1)


def _lateral_weave(lateral):
    """Back-and-forth lateral motion beyond one monotone shift or one bump.

    Total variation of e(t) (with e(0)=0) minus the variation a unimodal
    profile needs. Lane shifts / single nudges give ~0, S-curves and weaving
    tracker overshoot give the extra excursion length in metres."""
    e=torch.cat((torch.zeros_like(lateral[...,:1]),lateral),-1)
    total=torch.diff(e,dim=-1).abs().sum(-1)
    first,last=e[...,0],e[...,-1]
    unimodal=torch.maximum(2*e.amax(-1)-first-last,first+last-2*e.amin(-1))
    return (total-unimodal).clamp_min(0)


def tube_proposals(values,cfg,specs):
    gt=values['ego_agent_future'];B,T,_=gt.shape;K=len(specs)
    tt=torch.arange(1,T+1,device=gt.device,dtype=gt.dtype)*cfg.dt
    duration=gt.new_tensor([s[2] for s in specs])[None,:,None]
    u=(tt[None,None]/duration).clamp(0,1);w=10*u**3-15*u**4+6*u**5
    forward=torch.stack((gt[...,2].cos(),gt[...,2].sin()),-1)
    normal=torch.stack((-forward[...,1],forward[...,0]),-1)
    s=gt.new_tensor([x[0] for x in specs])[None,:,None]
    d=gt.new_tensor([x[1] for x in specs])[None,:,None]
    xy=gt[:,None,:,:2]+s[...,None]*w[...,None]*forward[:,None]+d[...,None]*w[...,None]*normal[:,None]
    return torch.cat((xy,gt[:,None,:,2:].expand(-1,K,-1,-1)),dim=-1)


def _quintic(u):
    return u*u*u*(10.-15.*u+6.*u*u)


def _quintic_slope(u):
    return 30.*u*u*(1.-u)**2


def _travel_direction(values):
    ego=values['ego_current_state'];gt=values['ego_agent_future']
    return torch.where((ego[:,4]<-.05)|((ego[:,4].abs()<=.05)&(gt[:,-1,0]<-.5)),-1.,1.)


def _offset_specs(cfg):
    """(longitudinal_m, lateral_m, transition_scale); GT itself is excluded."""
    scales=tuple(cfg.lateral_transition_scales)
    return [(lon,lat,scale) for scale in scales for lon in cfg.longitudinal_offsets
            for lat in cfg.lateral_offsets
            if not (lon==0 and lat==0) and not (lat==0 and scale!=scales[0])]


def _rescue_specs(cfg):
    """Fine longitudinal grid with small, slow lateral shifts for hard scenes."""
    return [(lon,lat,1.) for lon in (-6.,-3.,-1.,1.,3.,6.) for lat in (-.9,-.45,0.,.45,.9)]


def smooth_proposals(values,cfg,specs):
    """Differentially-flat GT-Frenet proposals; no rollout loop.

    Longitudinal: monotone time-warp tau(t)=t+delta*w(t/H), delta ~ lon/v_mean,
      |delta|<H/1.875 keeps tau'>0, tau'(0)=1 and tau''(0)=0, so speed and
      acceleration at t=0 equal GT's (consistent with ego_current_state).
    Lateral: d(sigma)=d*w(sigma/L) over GT *arc length* sigma, so the car never
      moves sideways without moving forward. L>=1.875|d|/tan(theta) bounds the
      added heading to theta, L also >= min metres and >= v_mean*min seconds.
      |d| shrinks on short paths and on the inner side of tight GT turns.
    The profile is monotone, so S-curves / weaving cannot be generated.
    Poses are GT poses at tau (linear interpolation, straight extrapolation
    past 8 s) plus d*normal; yaw = GT yaw + direction*atan(d').
    """
    gt=values['ego_agent_future'];B,T,_=gt.shape;K=len(specs);dt=cfg.dt
    full=torch.cat((gt.new_zeros(B,1,3),gt),1)
    step=full[:,1:,:2]-full[:,:-1,:2];ds=step.norm(dim=-1)
    arc=torch.cat((gt.new_zeros(B,1),ds.cumsum(1)),1)
    horizon=T*dt
    v_mean=(arc[:,-1]/horizon).clamp_min(.5)
    v_end=step[:,-1]/dt
    lon=gt.new_tensor([s[0] for s in specs]);lat=gt.new_tensor([s[1] for s in specs])
    scale=gt.new_tensor([s[2] for s in specs])
    delta=(lon[None]/v_mean[:,None]).clamp(-.8*horizon/1.875,horizon/1.875)
    t=torch.arange(1,T+1,device=gt.device,dtype=gt.dtype)*dt
    tau=t[None,None]+delta[...,None]*_quintic(t/horizon)[None,None]
    q=tau/dt
    i0=q.floor().clamp(0,T-1).long();frac=(q-i0.to(q.dtype)).clamp(0,1)
    extra=(q-T).clamp_min(0)*dt
    fullK=full[:,None].expand(B,K,T+1,3)
    p0=fullK.gather(2,i0[...,None].expand(-1,-1,-1,3));p1=fullK.gather(2,(i0+1)[...,None].expand(-1,-1,-1,3))
    base_xy=p0[...,:2]+frac[...,None]*(p1[...,:2]-p0[...,:2])+extra[...,None]*v_end[:,None,None]
    base_yaw=p0[...,2]+frac*_wrap(p1[...,2]-p0[...,2])
    arcK=arc[:,None].expand(B,K,T+1)
    sigma=arcK.gather(2,i0)*(1-frac)+arcK.gather(2,i0+1)*frac+extra*v_end.norm(dim=-1)[:,None,None]
    tan=math.tan(cfg.lateral_max_heading_rad)
    length=torch.maximum(torch.full_like(delta,cfg.lateral_min_transition_m),
                         (v_mean*cfg.lateral_min_transition_s)[:,None].expand(B,K))
    length=torch.maximum(length,1.875*lat.abs()[None]/tan)*scale[None]
    length=torch.minimum(length,sigma[...,-1].clamp_min(1e-3))
    magnitude=torch.minimum(lat.abs()[None].expand(B,K),length*tan/1.875)
    direction=_travel_direction(values)
    kappa=torch.where(ds>.2,_wrap(full[:,1:,2]-full[:,:-1,2])/ds.clamp_min(.2),
                      torch.zeros_like(ds))*direction[:,None]
    sign=torch.sign(lat)[None].expand(B,K)
    inner=(kappa[:,None]*(sign*magnitude)[...,None]).amax(-1).clamp_min(0)
    limit=cfg.max_offset_curvature_product
    magnitude=magnitude*torch.where(inner>limit,limit/inner.clamp_min(1e-6),torch.ones_like(inner))
    d=(sign*magnitude)[...,None];L=length[...,None]
    u=(sigma/L).clamp(0,1)
    offset=d*_quintic(u);slope=d*_quintic_slope(u)/L
    normal=torch.stack((-base_yaw.sin(),base_yaw.cos()),-1)
    xy=base_xy+offset[...,None]*normal
    yaw=_wrap(base_yaw+direction[:,None,None]*torch.atan(slope))
    return torch.cat((xy,yaw[...,None]),-1)


def tube_track(proposal,values,cfg):
    """Forward/reverse rollout via a virtual travel frame; real poses and initial
    state remain unchanged. No map speed query or map projection is used.
    """
    ego=values['ego_current_state'];gt=values['ego_agent_future']
    direction=_travel_direction(values)
    fixed_steering,_=_effective_initial_steering(values,cfg)
    result=torch.empty_like(proposal)
    for reverse in (False,True):
        ids=(direction<0 if reverse else direction>0).nonzero().flatten()
        if not len(ids):continue
        poses=proposal[ids].clone();state=ego[ids].clone();conf=cfg
        state[:,8]=fixed_steering[ids]
        if reverse:
            poses[...,:2]*=-1;state[:,4:8]*=-1;state[:,8]*=-1
            conf=replace(cfg,max_accel=cfg.max_decel,max_decel=cfg.max_accel)
        tracked=_tube_bicycle(poses,state,conf)
        if reverse:tracked[...,:2]*=-1
        result[ids]=tracked
    return result


def _tube_bicycle(proposal, ego, cfg, speed_limits=None):
    """Pure-pursuit tracker with bounded speed and steering controls.

    The 80-step loop runs all B*K states together.
    Integration uses interval midpoint speed and heading at the rear axle.
    """
    B, K, T, _ = proposal.shape
    xy = proposal.new_zeros(B, K, 2)
    yaw = proposal.new_zeros(B, K)
    speed = ego[:, 4].clamp_min(0.)[:, None].expand(B, K).clone()
    accel = ego[:, 6][:, None].expand(B, K).clone()
    steering = ego[:, 8][:, None].expand(B, K).clone()
    steps = torch.diff(proposal[..., :2], dim=2, prepend=torch.zeros_like(proposal[:, :, :1, :2]))
    reference_yaw = proposal[..., 2]
    forward = torch.stack((reference_yaw.cos(), reference_yaw.sin()), -1)
    desired_speed = (steps * forward).sum(-1).clamp_min(0.) / cfg.dt
    if speed_limits is None:
        speed_limits = torch.full_like(desired_speed, cfg.max_speed)
    desired_speed = torch.minimum(desired_speed, speed_limits)
    history = []
    for i in range(T):
        fwd = torch.stack((yaw.cos(), yaw.sin()), -1)
        reference_previous = torch.zeros_like(xy) if i == 0 else proposal[:, :, i - 1, :2]
        error = ((reference_previous - xy) * fwd).sum(-1)
        previous_target_speed = ego[:, 4][:, None] if i == 0 else desired_speed[:, :, i - 1]
        feedforward_accel = (desired_speed[:, :, i] - previous_target_speed) / cfg.dt
        reference_start_speed = desired_speed[:, :, i] - .5 * cfg.dt * feedforward_accel
        v_goal = torch.minimum((reference_start_speed + .6 * error).clamp(0., cfg.max_speed), speed_limits[:, :, i])
        # Feedforward follows the C2 goal's braking/rejoining acceleration; using
        # only delayed speed feedback overshoots a narrow GT tube during recovery.
        a_goal = (feedforward_accel + (v_goal - speed) / .6).clamp(-cfg.max_decel, cfg.max_accel)
        accel = a_goal.clamp(accel - cfg.max_jerk * cfg.dt, accel + cfg.max_jerk * cfg.dt)
        next_speed = (speed + accel * cfg.dt).clamp_min(0.)
        # Use a speed-dependent, at least 0.4s lookahead. Gather is batched.
        look = ((0.4 + .025 * speed) / cfg.dt).long().clamp(4, 12)
        ix = (i + look).clamp(max=T - 1)
        target = proposal[..., :2].gather(2, ix[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)
        delta = target - xy
        look_dist = delta.norm(dim=-1).clamp_min(0.5)
        alpha = _wrap(torch.atan2(delta[..., 1], delta[..., 0]) - yaw)
        curvature = 2 * torch.sin(alpha) / look_dist
        steering_goal = torch.atan(cfg.wheelbase * curvature).clamp(-cfg.max_steering_rad, cfg.max_steering_rad)
        steering_goal = torch.where(v_goal > .2, steering_goal, torch.zeros_like(steering_goal))
        next_steering = steering_goal.clamp(steering - cfg.max_steering_rate_radps * cfg.dt,
                                          steering + cfg.max_steering_rate_radps * cfg.dt)
        v_mid = .5 * (speed + next_speed)
        steer_mid = .5 * (steering + next_steering)
        yaw_step = v_mid * torch.tan(steer_mid) / cfg.wheelbase * cfg.dt
        yaw_mid = yaw + .5 * yaw_step
        xy = xy + v_mid[..., None] * cfg.dt * torch.stack((yaw_mid.cos(), yaw_mid.sin()), -1)
        yaw = _wrap(yaw + yaw_step)
        speed, steering = next_speed, next_steering
        history.append(torch.cat((xy, yaw[..., None]), -1))
    return torch.stack(history, dim=2)


def _tube_prepare_actors(values,cfg):
    """Keep observed futures exactly. Complete missing tails from the latest
    observed future state, not a fresh extrapolation from t=0 (which teleports).
    Original V16 uncertainty inflation and actor dimensions remain unchanged.
    No actor is removed on account of a GT collision.
    """
    actors=_prepare_actors(values,cfg)
    history=values['neighbor_agents_past'];B,N,H,_=history.shape
    observed=((history[...,8:11].sum(-1)>.5)&(history[...,6]>.1)&(history[...,7]>.1)&(history[...,2:4].norm(dim=-1)>.5))
    index=torch.arange(H,device=history.device)[None,None].expand(B,N,H)
    last=torch.where(observed,index,-torch.ones_like(index)).amax(-1)
    state=history.gather(2,last.clamp_min(0)[...,None,None].expand(-1,-1,1,11)).squeeze(2)
    future=values['_actor_future'].transpose(1,2)
    mask=values['_actor_future_mask'].transpose(1,2)&(last>=0)[:,None]
    poses=torch.cat((actors['pos'][:,:1,:N],future[...,:2]),1)
    yaws=torch.cat((actors['yaw'][:,:1,:N],future[...,2]),1)
    observed=torch.cat((torch.ones_like(mask[:,:1]),mask),1)
    times=torch.arange(poses.shape[1],device=history.device)[None,:,None].expand(B,-1,N)
    latest=torch.where(observed,times,torch.zeros_like(times)).cummax(dim=1).values
    previous=torch.cat((torch.zeros_like(latest[:,:1]),latest[:,:-1]),1)
    previous_pos=poses.gather(1,previous[...,None].expand(-1,-1,-1,2))
    velocities=(poses-previous_pos)/((times-previous).clamp_min(1)*cfg.dt)[...,None]
    velocities[:,0]=state[...,4:6]
    last_pos=poses.gather(1,latest[...,None].expand(-1,-1,-1,2))
    last_velocity=velocities.gather(1,latest[...,None].expand(-1,-1,-1,2))
    actors['pos'][:,:,:N]=last_pos+(times-latest)[...,None]*cfg.dt*last_velocity
    actors['yaw'][:,:,:N]=yaws.gather(1,latest)
    return actors


def tube_timing_variants(anchors,cfg):
    """Change signed travel distance smoothly while reusing feasible yaw.

    This preserves reverse motion and initial position/heading; the final audit
    still checks acceleration, steering, collision and GT distance from poses.
    """
    B,A,T,_=anchors.shape
    specs=[(start,end,ds) for end in (8.,6.,4.) for start in (2.,1.,3.)
           if end>start for ds in (-2.,2.,-1.,1.,-3.,3.,-.5,.5)]
    times=torch.arange(1,T+1,device=anchors.device,dtype=anchors.dtype)*cfg.dt
    start=anchors.new_tensor([s[0] for s in specs]);duration=anchors.new_tensor([s[1]-s[0] for s in specs])
    amount=anchors.new_tensor([s[2] for s in specs])
    u=((times[None]-start[:,None])/duration[:,None]).clamp(0,1)
    offset=amount[:,None]*(10*u**3-15*u**4+6*u**5)
    delta=torch.diff(offset,dim=-1,prepend=torch.zeros_like(offset[:,:1]))
    steps=torch.diff(anchors[...,:2],dim=2,prepend=torch.zeros_like(anchors[:,:,:1,:2]))
    yaw=anchors[...,2];previous=torch.cat((torch.zeros_like(yaw[...,:1]),yaw[...,:-1]),-1)
    middle=previous+.5*_wrap(yaw-previous)
    direction=torch.stack((middle.cos(),middle.sin()),-1)
    signed_length=(steps*direction).sum(-1)
    travel_sign=torch.where(signed_length.sum(-1)<0,-1.,1.)
    length=travel_sign[:,:,None,None]*(travel_sign[:,:,None,None]*(signed_length[:,:,None]+delta[None,None])).clamp_min(0.)
    xy=(length[...,None]*direction[:,:,None]).cumsum(3)
    poses=torch.cat((xy,yaw[:,:,None,:,None].expand(-1,-1,len(specs),-1,-1)),-1)
    return poses.transpose(1,2).reshape(B,len(specs)*A,T,3)


def tube_low_speed_rescue(values,cfg):
    """Generate physically integrated comfort-oriented recovery from current state.
    Targets include near-stop and late motion not tied to tiny GT arc length.
    Still requires external tube_validate gate for GT and collision safety.
    """
    gt=values['ego_agent_future'];ego=values['ego_current_state'];B,T,_=gt.shape;dt=cfg.dt
    device=gt.device;dtype=gt.dtype
    # Distances along original local forward axis. Include several scales reachable in 8s.
    gt_arc=torch.linalg.vector_norm(torch.diff(gt[...,:2],dim=1,prepend=gt.new_zeros(B,1,2)),dim=-1).sum(-1)
    offsets=gt.new_tensor([.7,1.4,2.2,3.0,3.8,4.6])
    target_dist=torch.minimum((gt_arc[:,None]+offsets[None]).clamp_min(.5),gt_arc[:,None]+cfg.max_gt_final_deviation_m-.2)
    # Extra near-GT-distance branch, retained even if strict minimum ADE excludes it.
    target_dist=torch.cat((gt_arc[:,None].clamp_min(.1),target_dist),1)
    steer_offsets=gt.new_tensor([-.10,0.,.10])
    taus=gt.new_tensor([.5, 1.5])
    # B,[distance,steer,tau], -> B,K
    S=target_dist.shape[1];J=steer_offsets.numel();Q=taus.numel();K=S*J*Q
    travel=target_dist[:,:,None,None].expand(B,S,J,Q).reshape(B,K)
    steer_offset=steer_offsets[None,None,:,None].expand(B,S,J,Q).reshape(B,K)
    tau=taus[None,None,None,:].expand(B,S,J,Q).reshape(B,K)
    sign=torch.where((ego[:,4]<-.05)|((ego[:,4].abs()<=.05)&(gt[:,-1,0]<-.5)),-1.,1.)
    # Reverse is integrated in the vehicle heading frame using signed travel.
    speed=ego[:,4].abs()[:,None].expand(B,K).clone()
    accel=(ego[:,6]*sign)[:,None].expand(B,K).clone()
    corrected_steer,_=_effective_initial_steering(values,cfg)
    steering=corrected_steer[:,None].expand(B,K).clone()
    yaw=gt.new_zeros((B,K));xy=gt.new_zeros((B,K,2))
    Tsec=T*dt
    q=torch.exp(-Tsec/tau)
    a=tau*(1-q)
    vc=((travel-speed*a)/(Tsec-a)).clamp(0.,min(4.,cfg.max_speed))
    # Start from observed steering and slew toward modest target angles.
    goal=(steer_offset).clamp(-cfg.max_steering_rad*.75,cfg.max_steering_rad*.75)
    result=[]
    for t in range(T):
        ti=(t+.5)*dt
        desired_accel=(vc - ego[:,4].abs()[:,None]) * torch.exp(torch.as_tensor(-ti,device=device,dtype=dtype)/tau) / tau
        desired_accel=desired_accel.clamp(-cfg.max_decel,cfg.max_accel)
        accel=desired_accel.clamp(accel-cfg.max_jerk*dt,accel+cfg.max_jerk*dt)
        next_speed=(speed+accel*dt).clamp_min(0.)
        next_steer=goal.clamp(steering-cfg.max_steering_rate_radps*dt,
                                   steering+cfg.max_steering_rate_radps*dt)
        mid_steer=.5*(steering+next_steer)
        mid_speed=.5*(speed+next_speed)
        yaw_step=sign[:,None]*mid_speed * torch.tan(mid_steer)/cfg.wheelbase*dt
        yaw_mid=yaw+.5*yaw_step
        xy=xy+sign[:,None,None]*mid_speed[...,None]*dt*torch.stack((yaw_mid.cos(),yaw_mid.sin()),-1)
        yaw=torch.atan2(torch.sin(yaw+yaw_step),torch.cos(yaw+yaw_step))
        speed,steering=next_speed,next_steer
        result.append(torch.cat((xy,yaw[...,None]),dim=-1))
    return torch.stack(result,2)


def tube_signed_speed_rescue(values, cfg):
    """Signed-velocity bicycle search: supports brake -> stop -> reverse / drive.

    Unlike single-gear low-speed rescue, uses signed GT progress over vehicle yaw
    as the reference and smoothly perturbs the longitudinal speed. Bounded jerk,
    acceleration, steering and steering-rate are enforced during integration;
    all output poses must STILL pass tube_validate and collision audits.
    """
    gt, ego = values['ego_agent_future'], values['ego_current_state']
    B, T, _ = gt.shape
    dt = cfg.dt
    prev = torch.cat((gt.new_zeros(B, 1, 3), gt[:, :-1]), 1)
    dyaw = _wrap(gt[..., 2] - prev[..., 2])
    middle = prev[..., 2] + .5 * dyaw
    signed_distance = ((gt[..., :2] - prev[..., :2]) *
                       torch.stack((middle.cos(), middle.sin()), -1)).sum(-1)
    reference_speed = signed_distance / dt
    # Gentle denoising, using replicate padding so t=0 motion is not pulled to zero.
    reference_speed = torch.nn.functional.avg_pool1d(
        torch.nn.functional.pad(reference_speed[:, None], (2,2), mode='replicate'), 5, stride=1)[:,0]
    steer_reference = torch.atan(cfg.wheelbase * dyaw / torch.where(
        signed_distance.abs() >= .02, signed_distance,
        torch.where(signed_distance < 0, -torch.full_like(signed_distance, .02),
                    torch.full_like(signed_distance, .02))))
    init_steer, _ = _effective_initial_steering(values, cfg)
    # Small perturbations, not a wholesale GT replacement; starting and ending
    # at rest remains allowed. A time delay gives more diverse stop-go behavior.
    offsets = (-.8,-.4,.0,.4,.8)
    onsets = (1.2,3.0,5.0)
    steer_biases = (-.08,0.,.08)
    specs = [(bias, start, steering_bias) for start in onsets
             for bias in offsets for steering_bias in steer_biases]
    K=len(specs)
    bias=gt.new_tensor([s[0] for s in specs])[None,:,None]
    start=gt.new_tensor([s[1] for s in specs])[None,:,None]
    steering_bias=gt.new_tensor([s[2] for s in specs])[None,:,None]
    t=torch.arange(1,T+1,device=gt.device,dtype=gt.dtype)[None,None]*dt
    ramp=_quintic(((t-start)/2.).clamp(0,1))
    desired=(reference_speed[:,None,:]+bias*ramp).clamp(-cfg.max_reverse_speed_mps,cfg.max_speed)
    v=ego[:,4,None].expand(B,K).clone()
    a=ego[:,6,None].expand(B,K).clone()
    delta=init_steer[:,None].expand(B,K).clone()
    xy=gt.new_zeros(B,K,2)
    yaw=gt.new_zeros(B,K)
    result=[]
    for i in range(T):
        # Signed acceleration -> naturally crosses through zero for gear changes.
        goal_a=((desired[:,:,i]-v)/.65).clamp(-cfg.max_decel,cfg.max_accel)
        a=goal_a.clamp(a-cfg.max_jerk*dt,a+cfg.max_jerk*dt)
        v2=(v+a*dt).clamp(-cfg.max_reverse_speed_mps,cfg.max_speed)
        # While practically stopped, a GT yaw derivative is unreliable; keep
        # the measured initial steering and slowly approach the specified bias.
        target_delta=torch.where(signed_distance[:,i,None].abs() >= .02,
            steer_reference[:,i,None].expand(B,K),init_steer[:,None].expand(B,K))
        target_delta=(target_delta+steering_bias[:,:,0]*ramp[:,:,i]).clamp(
            -cfg.max_steering_rad,cfg.max_steering_rad)
        delta2=target_delta.clamp(delta-cfg.max_steering_rate_radps*dt,
                                  delta+cfg.max_steering_rate_radps*dt)
        vm=.5*(v+v2)
        yaw_step=vm*torch.tan(.5*(delta+delta2))*dt/cfg.wheelbase
        mid=yaw+.5*yaw_step
        xy=xy+vm[...,None]*dt*torch.stack((mid.cos(),mid.sin()),-1)
        yaw=_wrap(yaw+yaw_step)
        v,delta=v2,delta2
        result.append(torch.cat((xy,yaw[...,None]),-1))
    return torch.stack(result,2)


@torch.no_grad()
def tube_feedback_rescue(values,cfg, steering_gain=.55, lateral_gain=.20, speed_gain=.35, extended=False):
    gt=values['ego_agent_future'];ego=values['ego_current_state'];B,T,_=gt.shape;dt=cfg.dt
    prev=torch.cat((gt.new_zeros(B,1,3),gt[:,:-1]),1)
    step=gt[...,:2]-prev[...,:2]
    dyaw=torch.atan2(torch.sin(gt[...,2]-prev[...,2]),torch.cos(gt[...,2]-prev[...,2]))
    mid=prev[...,2]+.5*dyaw
    signed=(step*torch.stack((mid.cos(),mid.sin()),-1)).sum(-1)
    ref_speed=signed/dt
    ref_speed=torch.nn.functional.avg_pool1d(torch.nn.functional.pad(ref_speed[:,None],(4,4),mode='replicate'),9,stride=1)[:,0]
    signed_safe=torch.where(signed.abs()>.04,signed,torch.where(signed<0,-torch.ones_like(signed)*.04,torch.ones_like(signed)*.04))
    ref_steer=torch.atan(cfg.wheelbase*dyaw/signed_safe)
    # Skip bad angles in near-stopped GT, use steady heading aligned curve average
    ref_steer=torch.where(signed.abs()>.04,ref_steer,torch.zeros_like(ref_steer))
    ref_steer=torch.nn.functional.avg_pool1d(torch.nn.functional.pad(ref_steer[:,None],(3,3),mode='replicate'),7,stride=1)[:,0]
    init_steer,_=_effective_initial_steering(values,cfg)
    if extended:
        offsets=(-1.6,-1.2,-.9,-.6,-.3,0.,.3,.6,.9,1.2,1.6)
        starts=(.4,1.5,3.,4.5,5.5)
        biases=(-.1,0.,.1)
    else:
        offsets=(-1.2,-.8,-.4,0.,.4,.8,1.2)
        starts=(.4,2.,4.)
        biases=(-.10,0.,.10)
    specs=[(o,s,b) for s in starts for o in offsets for b in biases]
    K=len(specs)
    offs=gt.new_tensor([s[0] for s in specs])[None,:]
    start=gt.new_tensor([s[1] for s in specs])[None,:]
    steering_bias=gt.new_tensor([s[2] for s in specs])[None,:]
    v=ego[:,4,None].expand(B,K).clone()
    a=ego[:,6,None].expand(B,K).clone()
    steering=init_steer[:,None].expand(B,K).clone()
    xy=gt.new_zeros((B,K,2));yaw=gt.new_zeros((B,K))
    poses=[]
    for i in range(T):
        t=(i+1)*dt
        ramp=(t-start).clamp_min(0)/1.7
        ramp=(ramp.clamp_max(1)**3*(10-15*ramp.clamp_max(1)+6*ramp.clamp_max(1)**2))
        vec=gt[:,None,i,:2]-xy
        fwd=torch.stack((yaw.cos(),yaw.sin()),-1)
        left=torch.stack((-yaw.sin(),yaw.cos()),-1)
        along=(vec*fwd).sum(-1)
        across=(vec*left).sum(-1)
        heading=torch.atan2(torch.sin(gt[:,None,i,2]-yaw),torch.cos(gt[:,None,i,2]-yaw))
        # nominal speed plus ramped intentional separation plus tracking correction
        desired_speed=(ref_speed[:,None,i] + offs*ramp + speed_gain*along).clamp(-cfg.max_reverse_speed_mps,cfg.max_speed)
        target_accel=((desired_speed-v)/.7).clamp(-cfg.max_decel,cfg.max_accel)
        a=target_accel.clamp(a-cfg.max_jerk*dt,a+cfg.max_jerk*dt)
        v2=(v+a*dt).clamp(-cfg.max_reverse_speed_mps,cfg.max_speed)
        speed_for_control=(ref_speed[:,None,i]+v).abs().clamp_min(.6)
        sign=torch.where((ref_speed[:,None,i]+v)<-.1,-1.,1.)
        target_steer=(ref_steer[:,None,i] + sign*(steering_gain*heading + lateral_gain*across)/speed_for_control + steering_bias*ramp)
        target_steer=target_steer.clamp(-cfg.max_steering_rad,cfg.max_steering_rad)
        next_steer=target_steer.clamp(steering-cfg.max_steering_rate_radps*dt,steering+cfg.max_steering_rate_radps*dt)
        vm=.5*(v+v2)
        yaw_step=vm*torch.tan(.5*(steering+next_steer))*dt/cfg.wheelbase
        mid_yaw=yaw+.5*yaw_step
        xy=xy+vm[...,None]*dt*torch.stack((mid_yaw.cos(),mid_yaw.sin()),-1)
        yaw=torch.atan2(torch.sin(yaw+yaw_step),torch.cos(yaw+yaw_step))
        v,steering=v2,next_steer
        poses.append(torch.cat((xy,yaw[...,None]),-1))
    return torch.stack(poses,2)


def _tube_search(values,context,cfg,prior=None,prior_mask=None):
    """Batch cheap offsets first; spend remaining budget only on hard scenes."""
    gt=values['ego_agent_future'];B,T,D=gt.shape
    pool=gt[:,None];valid=torch.zeros((B,1),dtype=torch.bool,device=gt.device)
    quality=gt.new_zeros(B,1)
    counts=torch.zeros(B,dtype=torch.long,device=gt.device)
    rounds=torch.zeros_like(counts)
    failures={k:torch.zeros_like(counts) for k in HARD_FLAGS}
    pred=gt[:,None].expand(-1,8,-1,-1).clone()
    selected=torch.zeros((B,8),dtype=torch.bool,device=gt.device)
    quota=cfg.min_valid_modes if cfg.stop_at_quota else cfg.target_non_gt_modes
    initial_actors={k:(v[:,:1] if k in ('pos','yaw','valid','uncertainty') else v)
                    for k,v in context['actors'].items()}
    blocked=_sat_collision(gt.new_zeros((B,1,1,3)),initial_actors,cfg).any(dim=(1,2,3))

    # Scene-wise measurements allow distinguishing failed generation from
    # insufficient geometric diversity or insufficient search budget.
    stage_stats = []

    def add(indices,proposals,name,semantic_mask=None):
        nonlocal pool,valid,quality,pred,selected
        if not len(indices) or proposals.shape[1] == 0:
            return
        subvalues=_subset(values,indices);subcontext=_subset(context,indices)
        good,score,_,flags=tube_validate(proposals,subvalues,cfg,subcontext)
        if semantic_mask is not None:
            good &= semantic_mask
        P=proposals.shape[1]
        full=gt[:,None].expand(-1,P,-1,-1).clone();full[indices]=proposals
        masks=torch.zeros((B,P),dtype=torch.bool,device=gt.device);masks[indices]=good
        scores=gt.new_full((B,P),-1e5);scores[indices]=score
        pool=torch.cat((pool,full),1);valid=torch.cat((valid,masks),1);quality=torch.cat((quality,scores),1)
        counts[indices]+=P;rounds[indices]+=1
        for key,vals in flags.items():failures[key][indices]+=vals.sum(1)
        pred,selected,_=select_diverse_candidates(pool,valid,quality,cfg)
        stat={'stage':name, 'candidate_count':torch.zeros(B,dtype=torch.long,device=gt.device),
              'valid_count':torch.zeros(B,dtype=torch.long,device=gt.device),
              'selected_total':selected[:,1:].sum(1).clone()}
        stat['candidate_count'][indices]=P
        stat['valid_count'][indices]=good.sum(1)
        stage_stats.append(stat)

    def deficient():
        return ((selected[:,1:].sum(1)<quota)&(counts<cfg.candidate_budget)&~blocked).nonzero().flatten()

    def remaining(ids):
        return int((cfg.candidate_budget-counts[ids]).amin().item())

    def stage(name, producer):
        ids=deficient()
        if not len(ids):return
        subvalues=_subset(values,ids)
        proposals=producer(subvalues)
        add(ids,proposals[:,:remaining(ids)],name)

    # Preserve ONLY input modes that pass the current strict physics/collision
    # audit; old validity flags alone are never trusted. This prevents re-runs
    # from discarding valuable already-refined labels when a bounded search
    # cannot rediscover them. They still compete in the same diversity selector.
    if prior is not None and prior_mask is not None:
        ids=(prior_mask.any(1)&~blocked).nonzero().flatten()
        if len(ids):
            count=remaining(ids)
            if count>0:
                add(ids,prior[ids,:,:][:,:count],'input_revalidated',
                    prior_mask[ids,:count])

    # Cheap direct offsets still solve easy cases, but do not consume the whole
    # budget before the signed-speed dynamics search has a chance to run.
    stage('frenet', lambda v:smooth_proposals(v,cfg,_offset_specs(cfg)))
    # V22 incorrectly restricted this to stop/go, negative speed or high steer.
    # Ordinary turning and acceleration scenes can also require this generator.
    stage('signed_bicycle', lambda v:tube_signed_speed_rescue(v,cfg))
    if cfg.feedback_rescue:
        # Closed-loop tracking keeps the integrated bicycle near the actual GT,
        # while still bounding jerk, steering slew and signed acceleration.
        stage('feedback_0',lambda v:tube_feedback_rescue(v,cfg,.55,.20,.35))
        stage('feedback_1',lambda v:tube_feedback_rescue(v,cfg,1.15,.35,.7))
        stage('feedback_2',lambda v:tube_feedback_rescue(v,cfg,3.0,1.2,.8))
    stage('low_speed',lambda v:tube_low_speed_rescue(v,cfg))
    stage('tracked',lambda v:tube_track(smooth_proposals(v,cfg,_offset_specs(cfg)),v,cfg))
    stage('fine_frenet',lambda v:smooth_proposals(v,cfg,_rescue_specs(cfg)))
    ids=deficient()
    if len(ids):
        anchors=pred[ids,1:]
        stage_out=tube_timing_variants(anchors,cfg)
        add(ids,stage_out[:,:remaining(ids)],'timing_variants')

    # A good central seed can block a full diverse set. Retry only deficient
    # scenes with more selection seeds; do not regenerate or relax validity.
    for seed_count in (16,64):
        ids=((selected[:,1:].sum(1)<quota)&(valid.sum(1)>=quota)).nonzero().flatten()
        if not len(ids):break
        retry,retry_mask,_=select_diverse_candidates(pool[ids],valid[ids],quality[ids],
            replace(cfg,selection_seed_count=max(cfg.selection_seed_count,seed_count)))
        better=retry_mask.sum(1)>selected[ids].sum(1)
        pred[ids]=torch.where(better[:,None,None,None],retry,pred[ids])
        selected[ids]=torch.where(better[:,None],retry_mask,selected[ids])

    # Stage F: labeled relaxed tier (code 3) only for scenes below the ACCEPTANCE
    # quota. Kinematic limits are unchanged; see _relaxed_cfg.
    relaxed_scene=torch.zeros(B,dtype=torch.bool,device=gt.device)
    ids=(selected[:,1:].sum(1)<cfg.min_valid_modes).nonzero().flatten()
    if cfg.relaxed_fallback and len(ids):
        rcfg=_relaxed_cfg(cfg)
        subvalues=_subset(values,ids);rcontext=tube_context(subvalues,rcfg)
        fresh=torch.cat((smooth_proposals(subvalues,rcfg,_offset_specs(rcfg)),
                         smooth_proposals(subvalues,rcfg,_rescue_specs(rcfg))),1)
        fresh=torch.cat((fresh,tube_track(fresh,subvalues,rcfg)),1)
        rpool=torch.cat((pool[ids],fresh),1)
        rgood,rscore,_,_=tube_validate(rpool,subvalues,rcfg,rcontext)
        rgood[:,0]=False
        rpred,rselected,_=select_diverse_candidates(rpool,rgood,rscore,rcfg)
        better=rselected[:,1:].sum(1)>selected[ids,1:].sum(1)
        pred[ids]=torch.where(better[:,None,None,None],rpred,pred[ids])
        selected[ids]=torch.where(better[:,None],rselected,selected[ids])
        relaxed_scene[ids]=better
        counts[ids]+=fresh.shape[1];rounds[ids]+=1

    return pred,selected,{'generated':counts,'rounds':rounds,'failures':failures,
                          'initial_collision':blocked,'relaxed_scene':relaxed_scene,
                          'stage_stats':stage_stats}


@torch.no_grad()
def _process_batch_general(items,cfg,device,out_dir,audit_only,config_hash):
    started=time.perf_counter();raw=[r for _,r in items]
    values=_stack(raw,device,cfg);context=tube_context(values,cfg)
    if audit_only:
        pred=torch.as_tensor(np.stack([_audit_input_modes(r) for r in raw]),device=device)
        selected=torch.ones(pred.shape[:2],dtype=torch.bool,device=device)
        search=None
    else:
        prior=prior_mask=None
        if cfg.preserve_input_modes:
            saved=[]; saved_mask=[]
            for record in raw:
                if _npz_candidate_valid(record):
                    saved.append(np.asarray(record['refined_trajectories'],np.float32))
                    flag=np.asarray(record['refined_only_valid_mask'],bool).copy()
                    if 'refined_source_code' in record:
                        flag &= np.isin(record['refined_source_code'],[0,3])
                    saved_mask.append(flag)
                else:
                    saved.append(np.broadcast_to(record['ego_agent_future'],(7,80,3)).copy())
                    saved_mask.append(np.zeros(7,bool))
            if any(x.any() for x in saved_mask):
                prior=torch.as_tensor(np.stack(saved),device=device)
                prior_mask=torch.as_tensor(np.stack(saved_mask),device=device)
        pred,selected,search=_tube_search(values,context,cfg,prior,prior_mask)
        selected[:,0]=True  # GT audit is separate from non-GT scene quota.
    is_gt=torch.zeros(pred.shape[:2],dtype=torch.bool,device=device);is_gt[:,0]=True
    valid,score,metrics,flags=tube_validate(pred,values,cfg,context,True,is_gt)
    valid &= selected
    relaxed=torch.zeros_like(valid)
    # Audit-only must recheck source_code=3 with the same labeled rescue-tier
    # policy that was used to create those outputs. Otherwise perfectly valid
    # relaxed trajectories are incorrectly marked invalid by the strict audit.
    if audit_only:
        labeled_relaxed=torch.as_tensor(np.stack([
            np.asarray(r.get('refined_source_code',np.full(7,2)),dtype=np.uint8)==3
            for r in raw]),device=device,dtype=torch.bool)
        relaxation_scenes=labeled_relaxed.any(1)
    else:
        labeled_relaxed=None
        relaxation_scenes=search['relaxed_scene']
    if bool(relaxation_scenes.any()):
        rid=relaxation_scenes.nonzero().flatten();rcfg=_relaxed_cfg(cfg)
        subvalues=_subset(values,rid)
        rvalid,_,_,_=tube_validate(pred[rid],subvalues,rcfg,tube_context(subvalues,rcfg),True,is_gt[rid])
        extra=rvalid&selected[rid]&~valid[rid];extra[:,0]=False
        if labeled_relaxed is not None:
            extra[:,1:] &= labeled_relaxed[rid]
        valid[rid]|=extra;relaxed[rid]=extra
    pc=pred.cpu().numpy();vc=valid.cpu().numpy();sc=score.cpu().numpy();rc=relaxed.cpu().numpy()
    fc={k:v.cpu().numpy() for k,v in flags.items()};mc={k:v.cpu().numpy() for k,v in metrics.items()}
    rows=[]
    for b,(rel,record) in enumerate(items):
        mask=vc[b];reasons={k:np.flatnonzero(v[b]).tolist() for k,v in fc.items()}
        counts={k:int(v[b]) for k,v in search['failures'].items()} if search else {}
        old=record.get('refined_only_valid_mask',record.get('refined_valid_mask'))
        if old is not None and np.asarray(old).shape==(7,):old=np.r_[False,old]
        row=_row_from_labels(rel,mask,sc[b],_static_from_record(record,cfg),reasons,cfg,counts,
            int(search['generated'][b])+1 if search else 8,
            int(search['rounds'][b]) if search else 0,old,audit_only)
        if search is not None:
            row['search_stages']=[{'stage':st['stage'],
                'attempted':int(st['candidate_count'][b]),
                'physically_valid':int(st['valid_count'][b]),
                'selected_distinct_after':int(st['selected_total'][b])}
                for st in search['stage_stats'] if int(st['candidate_count'][b])]
        row['input_refinement_valid_count']=int(np.asarray(record.get('refined_only_valid_mask',np.zeros(7))).sum())
        row['input_revalidated_physically_valid_count']=next((st['physically_valid'] for st in row.get('search_stages',[])
            if st['stage']=='input_revalidated'),0)
        row.update(_reverse_gt_metrics(record,cfg))
        row['reverse_steering_sign_normalized']=bool(_effective_initial_steering(
            _subset(values,torch.as_tensor([b],device=device)),cfg)[1][0])
        row.update(physics_valid_non_gt_count=int(mask[1:].sum()),
            physics_certified_distinct_count=int(mask[1:].sum()),
            refine_method=cfg.refine_method,validation_policy='gt_distance_dynamics_collision_gt_exempted_diversity' if cfg.ignore_gt_colliding_actors else 'gt_distance_dynamics_collision_diversity',
            map_audit='not_required',encoded_speed_limit_audit='not_required',
            excluded_vehicle_indices=(torch.where(context['raw_gt_colliding_actor_mask'][b])[0].cpu().tolist() if cfg.ignore_gt_colliding_actors else []),
            raw_gt_colliding_actor_indices=torch.where(context['raw_gt_colliding_actor_mask'][b])[0].cpu().tolist(),
            raw_gt_had_collision=bool(context['raw_gt_has_collision'][b]),
            gt_actor_collision_exemption=cfg.ignore_gt_colliding_actors,
            collision_validation_scope='obstacles_not_hit_by_GT' if cfg.ignore_gt_colliding_actors else 'all_obstacles',
            actor_completion='constant_velocity_from_latest_observation',
            actor_future_uncertain=bool(context['actors']['future_uncertain'][b]),
            candidate_budget=cfg.candidate_budget,invalid_refine_indices=np.flatnonzero(~mask[1:]).tolist(),
            refine_padding_indices=np.flatnonzero(~mask[1:]).tolist(),refine_padding_count=int((~mask[1:]).sum()),
            scene_blockers=[],metrics={k:v[b].tolist() for k,v in mc.items()},
            config_hash=config_hash)
        if not row['quota_met']:row['scene_rejection_reason']='bounded_search_insufficient_valid_distinct_modes'
        if search and bool(search['initial_collision'][b]):
            row.update(scene_blockers=['initial_collision'],scene_rejection_reason='initial_collision')
        relaxed_slots=rc[b,1:]
        row.update(relaxed_indices=(np.flatnonzero(relaxed_slots)+1).tolist(),
                   relaxed_mode_count=int(relaxed_slots.sum()),
                   strict_valid_non_gt_count=int((mask[1:]&~relaxed_slots).sum()))
        if not audit_only:
            payload=_source_payload(record);refined=pc[b,1:].astype(np.float32,copy=True)
            refined[~mask[1:]]=record['ego_agent_future']
            payload.update(refined_trajectories=refined,refined_only_valid_mask=mask[1:].copy(),
                           refined_source_code=np.where(mask[1:],np.where(relaxed_slots,3,0),2).astype(np.uint8),
                           refined_physics_valid_mask=mask[1:].copy(),
                           refined_gt_ignored_actor_mask=context['raw_gt_colliding_actor_mask'][b].cpu().numpy().astype(np.bool_) if cfg.ignore_gt_colliding_actors else np.zeros(37,np.bool_))
            _save_atomic(_safe_destination(out_dir,rel),payload,cfg.npz_compression_level)
            row.update(input_sha256=_input_fingerprint(record),refined_label_sha256=_label_fingerprint(payload))
        row['seconds']=(time.perf_counter()-started)/len(items)
        row['processing_completed']=not audit_only
        row['refinement_status']=(('diverse_physical_modes_relaxed_tier' if relaxed_slots.any() else 'diverse_physical_modes')
                                  if row['quota_met'] else 'gt_fallback_no_false_positives')
        rows.append(row)
    return rows


@torch.no_grad()
def _process_stationary_reuse(items,cfg,device,out_dir,config_hash,audit_only=False):
    """Bypass costly 384-mode search; copy exact GT into seven slots.

    The NPZ mask denotes supervised *usable slots* under user-selected GT reuse,
    NOT seven independently collision-free or diverse physical trajectories.
    `refined_physics_valid_mask` and `refined_source_code` preserve provenance.
    """
    start=time.perf_counter()
    records=[r for _,r in items]
    values=_stack(records,device,cfg)
    ctx=tube_context(values,cfg)
    true_gt=torch.ones((len(items),1),device=device,dtype=torch.bool)
    gt_valid,gt_score,gt_metrics,gt_flags=tube_validate(
        values['ego_agent_future'][:,None],values,cfg,ctx,is_gt=true_gt,full_collision=True)
    audit=gt_valid[:,0].cpu().numpy()
    scores=gt_score[:,0].cpu().numpy()
    metric_np={k:v[:,0].cpu().numpy() for k,v in gt_metrics.items()}
    flag_np={k:v[:,0].cpu().numpy() for k,v in gt_flags.items()}
    rows=[]
    for b,(rel,rec) in enumerate(items):
        gt=np.asarray(rec['ego_agent_future'],np.float32)
        stored_ok=True
        if audit_only:
            stored_ok=(('refined_trajectories' in rec) and
                np.array_equal(rec['refined_trajectories'],np.broadcast_to(gt,(7,80,3))) and
                np.array_equal(rec.get('refined_source_code'),np.ones(7,dtype=np.uint8)) and
                np.array_equal(rec.get('refined_only_valid_mask'),np.ones(7,dtype=np.bool_)) and
                np.array_equal(rec.get('refined_physics_valid_mask'),np.full(7,bool(audit[b]),np.bool_)) and
                np.array_equal(rec.get('refined_gt_ignored_actor_mask'),
                    ctx['raw_gt_colliding_actor_mask'][b].cpu().numpy() if cfg.ignore_gt_colliding_actors else np.zeros(37,np.bool_)))
        mask=np.r_[bool(audit[b]),np.full(7,stored_ok,dtype=bool)]
        score=np.full(8,float(scores[b]),np.float32)
        reasons={k:([0] if bool(v[b]) else []) for k,v in flag_np.items()}
        if not stored_ok:
            reasons['gt_slot_mismatch']=list(range(1,8))
        old=rec.get('refined_only_valid_mask',rec.get('refined_valid_mask'))
        if old is not None and np.asarray(old).shape==(7,):old=np.r_[False,old]
        row=_row_from_labels(rel,mask,score,True,reasons,cfg,{},1,0,old,audit_only)
        payload=_source_payload(rec)
        if not audit_only:
            payload.update(refined_trajectories=np.repeat(gt[None],7,axis=0),
                           refined_only_valid_mask=np.ones(7,dtype=np.bool_),
                           refined_source_code=np.ones(7,dtype=np.uint8),
                           refined_physics_valid_mask=np.full(7,bool(audit[b]),np.bool_),
                           refined_gt_ignored_actor_mask=ctx['raw_gt_colliding_actor_mask'][b].cpu().numpy().astype(np.bool_) if cfg.ignore_gt_colliding_actors else np.zeros(37,np.bool_))
            _save_atomic(_safe_destination(out_dir,rel),payload,cfg.npz_compression_level)
        row.update(_reverse_gt_metrics(rec,cfg))
        row['reverse_steering_sign_normalized']=bool(_effective_initial_steering(
            _subset(values,torch.as_tensor([b],device=device)),cfg)[1][0])
        row.update(refine_method='stationary_gt_reuse',validation_policy='stationary_gt_reuse_no_diversity_claim',
                   map_audit='not_required',encoded_speed_limit_audit='not_required',
                   excluded_vehicle_indices=(torch.where(ctx['raw_gt_colliding_actor_mask'][b])[0].cpu().tolist() if cfg.ignore_gt_colliding_actors else []),
            raw_gt_colliding_actor_indices=torch.where(ctx['raw_gt_colliding_actor_mask'][b])[0].cpu().tolist(),
            raw_gt_had_collision=bool(ctx['raw_gt_has_collision'][b]),
            gt_actor_collision_exemption=cfg.ignore_gt_colliding_actors,
            collision_validation_scope='obstacles_not_hit_by_GT' if cfg.ignore_gt_colliding_actors else 'all_obstacles',
            actor_completion='constant_velocity_from_latest_observation',
                   actor_future_uncertain=bool(ctx['actors']['future_uncertain'][b]),
                   candidate_budget=cfg.candidate_budget,invalid_refine_indices=[],
                   refine_padding_indices=[],refine_padding_count=0,scene_blockers=[],
                   metrics={k:[float(v[b])]*8 for k,v in metric_np.items()},
                   config_hash=config_hash,
                   physics_valid_non_gt_count=7 if bool(audit[b]) and stored_ok else 0,
                   physics_certified_distinct_count=0,
                   stationary_gt_proxy_audit_passed=bool(audit[b]),
                   refinement_status='stationary_gt_reuse' if stored_ok else 'invalid_stationary_reuse',
                   processing_completed=not audit_only,
                   seconds=(time.perf_counter()-start)/len(items))
        if not audit_only:
            row.update(input_sha256=_input_fingerprint(rec),
                       refined_label_sha256=_label_fingerprint(payload))
        rows.append(row)
    return rows


@torch.no_grad()
def _process_batch(items,cfg,device,out_dir,audit_only,config_hash):
    if not cfg.stationary_quota_exempt:
        return _process_batch_general(items,cfg,device,out_dir,audit_only,config_hash)
    stationary=[item for item in items if _static_from_record(item[1],cfg) and
                (not audit_only or np.array_equal(item[1].get('refined_source_code'),np.ones(7,np.uint8)))]
    stationary_ids={id(item) for item in stationary}
    moving=[item for item in items if id(item) not in stationary_ids]
    rows=[]
    if stationary:
        rows.extend(_process_stationary_reuse(stationary,cfg,device,out_dir,config_hash,audit_only))
    if moving:
        rows.extend(_process_batch_general(moving,cfg,device,out_dir,audit_only,config_hash))
    by_file={row['file']:row for row in rows}
    return [by_file[str(rel)] for rel,_ in items]


if __name__ == "__main__":
    sys.exit(main())
