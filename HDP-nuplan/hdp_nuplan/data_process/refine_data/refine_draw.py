#!/usr/bin/env python3
"""Plot ego GT, V17/V18/V19 refinements, actors and encoded lane geometry.

Dependencies: numpy, matplotlib. No torch / nuPlan required.

V18/V19: refined_trajectories [7,T,3] contains SEVEN non-GT modes;
refined_only_valid_mask [7] supplies validity. NEVER discard slot 0.
Legacy: refined_trajectories [8,T,3] contains GT followed by 7 modes.
If refine_audit_report.jsonl exists, scene status / GT audit are read from it.

Examples:
  python plot_real_trajectories_v20.py --refined-root /path/refined \
      --scope all --output overview.png --per-scene-dir plots
  python plot_real_trajectories_v20.py --npz 'scene(1).npz' --output scene.png
  python plot_real_trajectories_v20.py --npz scene.npz --time-s 4 \
      --future-mode recorded --output scene_t4.png
  # Save one single-panel image per scene, without a combined overview:
  python plot_real_trajectories_v20.py --refined-root /path/refined \
      --scope all --output None --per-scene-dir scene_plots

Actor footprints are center-referenced. Ego poses are rear-axle-referenced.
Future trajectories inferred from CV are never represented as ground truth.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
import matplotlib.patheffects as pe
import numpy as np

REFINE_COLORS = ('#2e64c5', '#ed912f', '#51a260', '#d8465f',
                 '#9263bf', '#986c48', '#df70b5')
ACTOR_COLORS = {'vehicle': '#15949c', 'pedestrian': '#b63892',
                'bicycle': '#bd870f', 'static': '#5c6875'}
STATIC_NAMES = ('construction sign', 'barrier', 'traffic cone', 'generic object')
REGIONS = {'sg-one-north': 'Singapore', 'us-ma-boston': 'Boston',
           'us-nv-las-vegas-strip': 'Las Vegas',
           'us-pa-pittsburgh-hazelwood': 'Pittsburgh'}


@dataclass
class Scene:
    name: str
    source: dict
    labels: dict
    gt: np.ndarray
    refinements: np.ndarray
    valid_mask: np.ndarray
    mode_names: list
    actors: list
    statics: list
    lane_quads: np.ndarray
    lane_centers: np.ndarray
    lane_edges: np.ndarray
    route_centers: np.ndarray
    config: dict
    status: str
    gt_valid: bool | None
    stationary: bool
    source_codes: np.ndarray
    physics_mask: np.ndarray
    ignored_actor_mask: np.ndarray
    audited: bool


def read_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def _scalar(value, default=None):
    if value is None:
        return default
    x = np.asarray(value)
    return x.item() if x.ndim == 0 or x.size == 1 else default


def _json_config(labels):
    raw = _scalar(labels.get('refined_config_json'), '{}')
    if not isinstance(raw, str):
        return {}
    try:
        result = json.loads(raw)
        return result if isinstance(result, dict) else {}
    except (ValueError, TypeError):
        warnings.warn('Invalid refined_config_json; using default vehicle dimensions')
        return {}


def _get_mask(labels, name, count):
    value = labels.get(name)
    if value is None:
        return None
    mask = np.asarray(value)
    if mask.shape != (count,):
        raise ValueError(f'{name} must be shape ({count},), got {mask.shape}')
    if not np.isin(mask, (0, 1)).all():
        raise ValueError(f'{name} must contain 0/1 validity flags')
    return mask.astype(bool)


def _decode_refinements(labels, gt):
    """Return non-GT modes; distinguish seven-only format from legacy GT+N.

    Do not infer validity from nonzero/padded/GT-like trajectories: these are
    semantic labels which must come from a validity mask.
    """
    T = len(gt)
    if 'refined_only_trajectories' in labels:
        trajectories = np.asarray(labels['refined_only_trajectories'], dtype=float)
        if trajectories.ndim != 3:
            raise ValueError('refined_only_trajectories must be [N,T,3]')
        mask = _get_mask(labels, 'refined_only_valid_mask', len(trajectories))
        if mask is None:
            raise ValueError('refined_only_trajectories needs refined_only_valid_mask')
        legacy_gt_slot = False
    elif 'refined_trajectories' in labels:
        stored = np.asarray(labels['refined_trajectories'], dtype=float)
        if stored.ndim != 3 or stored.shape[1:] != (T, 3):
            raise ValueError('refined_trajectories must have shape [N,T,3]')
        if len(stored) not in (7, 8):
            raise ValueError('refined_trajectories must contain 7 or 8 slots')
        seven_only_mask = _get_mask(labels, 'refined_only_valid_mask', 7)
        legacy_gt_slot = len(stored) == 8
        if len(stored) == 7 and seven_only_mask is None and 'refined_valid_mask' in labels:
            legacy_gt_slot = bool(np.allclose(stored[0], gt, rtol=0, atol=.002))
        if legacy_gt_slot:
            if not np.allclose(stored[0], gt, rtol=0, atol=.002):
                raise ValueError('legacy GT+N format has a non-GT first slot')
            trajectories = stored[1:]
            full_mask = _get_mask(labels, 'refined_valid_mask', len(stored))
            mask = seven_only_mask if seven_only_mask is not None else (full_mask[1:] if full_mask is not None else None)
        else:
            trajectories = stored
            mask = seven_only_mask
            if mask is None:
                mask = _get_mask(labels, 'refined_valid_mask', len(stored))
        if mask is None:
            raise ValueError('refined_trajectories exists but refined validity mask is missing')
    else:
        return np.empty((0, T, 3)), np.zeros(0, bool), [], np.zeros(0, np.uint8), np.zeros(0, bool)

    if trajectories.shape != (len(mask), T, 3):
        raise ValueError(f'Refinements {trajectories.shape} and valid mask {mask.shape} disagree')
    if len(mask) > 7:
        raise ValueError('at most 7 non-GT slots are supported')
    if not np.isfinite(trajectories).all():
        raise ValueError('refined_trajectories contains NaN/Inf')
    all_names = labels.get('refined_mode_names')
    if all_names is not None:
        all_names = [str(x) for x in np.asarray(all_names).tolist()]
        if len(all_names) == len(mask) + 1:
            names = all_names[1:]
        elif len(all_names) == len(mask):
            names = all_names
        else:
            warnings.warn('refined_mode_names length inconsistent; using R1..R7')
            names = [f'R{i+1}' for i in range(len(mask))]
    else:
        names = [f'R{i+1}' for i in range(len(mask))]

    codes = np.asarray(labels.get('refined_source_code', np.zeros(len(mask), np.uint8)))
    if codes.shape != mask.shape:
        warnings.warn('refined_source_code has unexpected shape; treating as unknown')
        codes = np.zeros(len(mask), np.uint8)
    physical = _get_mask(labels, 'refined_physics_valid_mask', len(mask))
    if physical is None:
        physical = np.zeros(len(mask), bool)
    return trajectories, mask, names, codes, physical


def lane_geometry(lanes):
    """Return polygon, center and edge segments without joining padded frames."""
    lanes = np.asarray(lanes, float)
    if lanes.ndim != 3 or lanes.shape[-1] < 8:
        return np.empty((0, 4, 2)), np.empty((0, 2, 2)), np.empty((0, 2, 2))
    a, b = lanes[:, :-1], lanes[:, 1:]
    seg = b[..., :2] - a[..., :2]
    length = np.linalg.norm(seg, axis=-1)
    normal = np.stack((-seg[..., 1], seg[..., 0]), -1) / np.maximum(length[..., None], 1e-8)
    left0, left1 = (a[..., 4:6] * normal).sum(-1), (b[..., 4:6] * normal).sum(-1)
    right0, right1 = (a[..., 6:8] * normal).sum(-1), (b[..., 6:8] * normal).sum(-1)
    good = ((np.abs(a[..., :8]).sum(-1) > 1e-5)
            & (np.abs(b[..., :8]).sum(-1) > 1e-5)
            & np.isfinite(a).all(-1) & np.isfinite(b).all(-1)
            & (length > .02) & (length < 30.)
            & (left0 * right0 < 0) & (left1 * right1 < 0)
            & (np.abs(left0 - right0) > .5) & (np.abs(left1 - right1) > .5))
    quads = np.stack((a[..., :2]+a[..., 4:6], b[..., :2]+b[..., 4:6],
                      b[..., :2]+b[..., 6:8], a[..., :2]+a[..., 6:8]), -2)[good]
    centers = np.stack((a[..., :2], b[..., :2]), -2)[good]
    edges = np.concatenate((quads[:, [0, 1]], quads[:, [3, 2]]), axis=0)
    return quads, centers, edges


def actor_tracks(source, dt, future_mode='auto'):
    if future_mode not in ('auto', 'cv', 'recorded'):
        raise ValueError('future_mode must be auto, cv or recorded')
    past = np.asarray(source['neighbor_agents_past'], float)
    future = source.get('neighbor_agents_future')
    future_mask = source.get('neighbor_agents_future_valid_mask', source.get('neighbor_agents_future_mask'))
    horizon = len(source['ego_agent_future'])
    times = np.arange(horizon + 1) * dt
    actors = []
    for i, history in enumerate(past):
        observed = ((history[:, 8:11].sum(-1) > .5) & (history[:, 6] > .1)
                    & (history[:, 7] > .1) & (np.linalg.norm(history[:, 2:4], axis=-1) > .5)
                    & np.isfinite(history).all(-1))
        idx = np.flatnonzero(observed)
        if len(idx) == 0:
            continue
        last = int(idx[-1]); state = history[last]
        age = (len(history) - 1 - last) * dt
        current = state[:2] + state[4:6] * age
        yaw = math.atan2(state[3], state[2])
        positions = current[None] + times[:, None] * state[4:6]
        headings = np.full(horizon + 1, yaw)
        recorded = np.zeros(horizon + 1, bool)
        # When current state is inferred from an earlier observation, t=0 is CV.
        recorded[0] = last == len(history) - 1 and future_mode != 'cv'
        if future_mode != 'cv' and future is not None:
            raw = np.asarray(future[i], float)
            if raw.shape != (horizon, 3):
                raise ValueError('neighbor_agents_future shape does not match ego horizon')
            ok = np.isfinite(raw).all(-1)
            if future_mask is not None:
                ok &= np.asarray(future_mask[i], bool)
            else:
                # All-zero frame is ambiguous without explicit validity: do NOT
                # pretend the actor vanished or that CV is recorded ground truth.
                ok &= np.abs(raw).sum(-1) > 1e-9
            positions[1:][ok] = raw[ok, :2]
            headings[1:][ok] = raw[ok, 2]
            recorded[1:] = ok
        if future_mode == 'recorded':
            positions[~recorded] = np.nan
            headings[~recorded] = np.nan
        history_xy = history[:, :2].copy()
        history_xy[~observed] = np.nan
        kind = ('vehicle', 'pedestrian', 'bicycle')[int(state[8:11].argmax())]
        actors.append({'id': f'N{i:02d}', 'slot': i, 'kind': kind,
                       'length': float(state[7]), 'width': float(state[6]),
                       'history': history_xy, 'positions': positions,
                       'headings': headings, 'recorded': recorded})
    statics = []
    for i, state in enumerate(np.asarray(source['static_objects'], float)):
        if (not np.isfinite(state).all() or state[6:10].sum() <= .5
                or state[4] <= .05 or state[5] <= .05
                or np.linalg.norm(state[2:4]) <= .5):
            continue
        statics.append({'id': f'S{i:02d}', 'slot': 32 + i,
                        'kind': STATIC_NAMES[int(state[6:10].argmax())],
                        'position': state[:2], 'yaw': math.atan2(state[3], state[2]),
                        'width': float(state[4]), 'length': float(state[5])})
    return actors, statics


def _stationary(source, cfg):
    gt = np.asarray(source['ego_agent_future'], float)
    state = np.asarray(source['ego_current_state'], float)
    return (np.linalg.norm(gt[:, :2], axis=-1).max() < cfg.get('stationary_distance_m', .5)
            and np.linalg.norm(gt[-1, :2] - gt[0, :2]) < cfg.get('stationary_distance_m', .5)
            and np.linalg.norm(state[4:6]) < cfg.get('stationary_speed_mps', .3))


def _audit_rows(folder):
    path = Path(folder) / 'refine_audit_report.jsonl'
    if not path.is_file():
        return {}
    rows = {}
    with path.open(encoding='utf-8') as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                if 'file' in item:
                    rows[str(Path(item['file']))] = item
    return rows


def load_scene(source_path, refined_path=None, future_mode='auto', audit=None):
    source_path = Path(source_path)
    refined_path = Path(refined_path) if refined_path is not None else source_path
    source = read_npz(source_path)
    labels = source if refined_path.resolve() == source_path.resolve() else read_npz(refined_path)
    gt = np.asarray(source['ego_agent_future'], float)
    if gt.ndim != 2 or gt.shape[1] != 3 or not np.isfinite(gt).all():
        raise ValueError('ego_agent_future must be finite [T,3]')
    if 'ego_agent_future' in labels and not np.array_equal(source['ego_agent_future'], labels['ego_agent_future']):
        raise ValueError('source and refined NPZ contain different original GT')
    cfg = {'dt': .1, 'ego_length': 5.176, 'ego_width': 2.297,
           'rear_axle_to_center': 1.461}
    cfg.update(_json_config(labels))
    dt = float(cfg['dt'])
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError('invalid dt')
    refinements, mask, names, source_codes, physics_mask = _decode_refinements(labels, gt)
    if audit is None:
        audit = _audit_rows(refined_path.parent).get(refined_path.name)
    audit = audit or {}
    # V18/V19 store these flags in the external JSONL, not the NPZ.
    stationary = bool(audit.get('gt_stationary', _scalar(labels.get('refined_gt_stationary'),
                     np.any((source_codes == 1) & mask) or _stationary(source, cfg))))
    gt_valid = audit.get('gt_valid', _scalar(labels.get('refined_gt_valid')))
    if gt_valid is not None:
        gt_valid = bool(gt_valid)
    inferred_status = ('unrefined' if len(mask) == 0 else
                       'accepted' if (stationary and np.any((source_codes == 1) & mask))
                       or mask.sum() >= 3 else 'rejected')
    status = str(audit.get('status', _scalar(labels.get('refined_status'), inferred_status)))
    ignore = np.asarray(labels.get('refined_gt_ignored_actor_mask', np.zeros(37, bool)), bool)
    if ignore.shape != (37,):
        warnings.warn('unexpected refined_gt_ignored_actor_mask shape, omitting markers')
        ignore = np.zeros(37, bool)
    actors, statics = actor_tracks(source, dt, future_mode)
    lane_quads, centers, edges = lane_geometry(source.get('lanes', np.empty((0, 2, 12))))
    route = lane_geometry(source.get('route_lanes', np.empty((0, 2, 12))))[1]
    return Scene(source_path.stem, source, labels, gt, refinements, mask, names,
                 actors, statics, lane_quads, centers, edges, route, cfg,
                 status, gt_valid, stationary, source_codes, physics_mask,
                 ignore, bool(audit))


def box_corners(position, yaw, length, width, rear_axle_to_center=0.):
    forward = np.array([math.cos(yaw), math.sin(yaw)])
    left = np.array([-forward[1], forward[0]])
    center = np.asarray(position, dtype=float) + rear_axle_to_center * forward
    corners = np.array([[-length / 2, -width / 2], [length / 2, -width / 2],
                        [length / 2, width / 2], [-length / 2, width / 2]])
    return center + corners[:, :1] * forward + corners[:, 1:] * left


def _line(ax, xy, mask, **kwargs):
    xy = np.asarray(xy, dtype=float).copy()
    xy[~np.asarray(mask, bool)] = np.nan
    ax.plot(xy[:, 0], xy[:, 1], **kwargs)


def scene_title(scene):
    token = str(_scalar(scene.source.get('token'), scene.name.rsplit('_', 1)[-1]))
    region = str(_scalar(scene.source.get('map_name'), scene.name.rsplit('_', 1)[0]))
    region = REGIONS.get(region, region)
    if scene.stationary and np.any((scene.source_codes == 1) & scene.valid_mask):
        desc = f'GT reused x{int(((scene.source_codes == 1) & scene.valid_mask).sum())} (not distinct)'
    else:
        desc = f'{int(scene.valid_mask.sum())} valid non-GT'
    return f'{region} / {token[:8]} | {desc} | {scene.status}'


def scene_bounds(scene, zoom=False, margin=8.):
    pts = [scene.gt[:, :2], np.zeros((1, 2)),
           box_corners([0., 0.], 0., scene.config['ego_length'],
                       scene.config['ego_width'], scene.config['rear_axle_to_center'])]
    if scene.valid_mask.any():
        pts.append(scene.refinements[scene.valid_mask, :, :2].reshape(-1, 2))
    if not zoom:
        if len(scene.lane_quads):
            pts.append(scene.lane_quads.reshape(-1, 2))
        for actor in scene.actors:
            pts.extend((actor['history'], actor['positions']))
        for obj in scene.statics:
            pts.append(box_corners(obj['position'], obj['yaw'], obj['length'], obj['width']))
    data = np.concatenate(pts, axis=0)
    data = data[np.isfinite(data).all(axis=1)]
    if len(data) == 0:
        return np.array([-margin-1.,-margin-1.]), np.array([margin+1.,margin+1.])
    lo, hi = data.min(axis=0) - margin, data.max(axis=0) + margin
    # Matplotlib complains on degenerate limits for zero-margin stationary scenes.
    small = (hi - lo) < 1e-6
    lo[small] -= 1.0
    hi[small] += 1.0
    return lo, hi


def _footprint(ax, position, yaw, length, width, color, label=None,
               estimated=False, ignored=False, ego_shift=0., alpha=.45, compact=False):
    if not np.isfinite(position).all() or not math.isfinite(yaw):
        return
    vertices = box_corners(position, yaw, length, width, ego_shift)
    ax.add_patch(Polygon(vertices, closed=True,
                         facecolor=color, edgecolor='#c52d1d' if ignored else color,
                         linewidth=2 if ignored else (1 if compact else 1.3),
                         linestyle=':' if estimated else '-',
                         alpha=alpha, zorder=6))
    center = vertices.mean(axis=0)
    ax.scatter(*center, color=color, s=9 if compact else 16, zorder=7,
               edgecolor='white', linewidth=.35)
    direction = np.array([math.cos(yaw), math.sin(yaw)]) * max(min(length * .45, 2.), .45)
    ax.annotate('', xy=center + direction, xytext=center,
                arrowprops={'arrowstyle': '-|>', 'color': color, 'lw': .75, 'mutation_scale': 7},
                zorder=8)
    if label:
        suffix = ('!' if ignored else '') + ('*' if estimated else '')
        ax.text(center[0]+.3, center[1]+.25, label + suffix,
                fontsize=6.5, color=color, zorder=9,
                path_effects=[pe.withStroke(linewidth=1.7, foreground='white')])


def _check_step(scene, time_s):
    dt = scene.config['dt']
    step = int(round(time_s / dt))
    if step < 0 or step > len(scene.gt) or abs(time_s-step*dt) > 1e-5:
        raise ValueError(f'time_s must be in [0,{len(scene.gt)*dt:g}] in increments of {dt:g}s')
    return step


def draw_scene(ax, scene, time_s=0., zoom=False, margin=8., labels=True, compact=False):
    step = _check_step(scene, time_s)
    ax.add_collection(PolyCollection(scene.lane_quads, facecolors='#e9eef3',
                                     edgecolors='none', alpha=.8, zorder=0))
    ax.add_collection(LineCollection(scene.lane_edges, colors='#a6b2be',
                                     linewidths=.5, alpha=.55, zorder=1))
    ax.add_collection(LineCollection(scene.lane_centers, colors='#b7c1cd',
                                     linewidths=.5, linestyles=':', alpha=.75, zorder=1))
    ax.add_collection(LineCollection(scene.route_centers, colors='#93c5db',
                                     linewidths=1.1, linestyles=':', alpha=.7, zorder=1))
    lo, hi = scene_bounds(scene, zoom, margin)
    for actor in scene.actors:
        color = ACTOR_COLORS[actor['kind']]
        ax.plot(actor['history'][:, 0], actor['history'][:, 1], color=color,
                lw=.7, ls=':', alpha=.4, zorder=2)
        observed = actor['recorded']
        _line(ax, actor['positions'], observed, color=color, lw=.8,
              ls='--', alpha=.65, zorder=3)
        # Only CV frames are drawn in gray; do not mark boundary GT frames CV.
        _line(ax, actor['positions'], ~observed, color='#869099', lw=.7,
              ls=':', alpha=.6, zorder=2)
        center = actor['positions'][step]
        in_view = np.isfinite(center).all() and (center >= lo).all() and (center <= hi).all()
        _footprint(ax, center, actor['headings'][step], actor['length'], actor['width'], color,
                   label=actor['id'] if labels and in_view else None,
                   estimated=not observed[step],
                   ignored=bool(scene.ignored_actor_mask[actor['slot']]), compact=compact)
    for static in scene.statics:
        loc = static['position']
        static_in_view = (loc >= lo).all() and (loc <= hi).all()
        _footprint(ax, loc, static['yaw'], static['length'],
                   static['width'], ACTOR_COLORS['static'],
                   label=static['id'] if labels and static_in_view else None,
                   ignored=bool(scene.ignored_actor_mask[static['slot']]),
                   alpha=.7, compact=compact)
    if 'ego_past' in scene.source:
        past = np.asarray(scene.source['ego_past'], dtype=float)
        if past.ndim == 2 and past.shape[1] >= 2:
            ax.plot(past[:, 0], past[:, 1], color='#30363d', lw=.9,
                    ls=':', alpha=.4, zorder=3)
    initial = np.asarray(scene.source['ego_current_state'], float)
    ego_xy0 = initial[:2]
    gt_xy = np.vstack((ego_xy0, scene.gt[:, :2]))
    ax.plot(gt_xy[:, 0], gt_xy[:, 1], color='#121820', ls=(0, (5, 3)), lw=2.3,
            zorder=5, path_effects=[pe.withStroke(linewidth=3.3, foreground='white', alpha=.7)])
    ax.scatter(*gt_xy[-1], color='#111820', marker='x', s=18, zorder=7)
    for i, pose in enumerate(scene.refinements):
        if not scene.valid_mask[i] or scene.mode_names[i] == 'padding_invalid':
            continue
        # GT reuse is a single GT, NOT seven artificially diverse trajectories.
        if scene.source_codes[i] == 1:
            continue
        xy = np.vstack((ego_xy0, pose[:, :2]))
        ax.plot(xy[:, 0], xy[:, 1], color=REFINE_COLORS[i], lw=1.8,
                alpha=.95, zorder=5)
        ax.scatter(*xy[-1], s=22, color=REFINE_COLORS[i],
                   zorder=7, edgecolor='white', linewidth=.35)
        if labels:
            ax.annotate(f'R{i+1}', xy=xy[-1], xytext=(4, (i % 3-1)*8),
                        textcoords='offset points', color=REFINE_COLORS[i],
                        fontsize=7, zorder=9,
                        path_effects=[pe.withStroke(linewidth=1.5, foreground='white')])
    if step == 0:
        ego_pose = np.array([initial[0], initial[1], math.atan2(initial[3], initial[2])])
    else:
        ego_pose = scene.gt[step-1]
    vertices = box_corners(ego_pose[:2], ego_pose[2],
                           scene.config['ego_length'], scene.config['ego_width'],
                           scene.config['rear_axle_to_center'])
    ax.add_patch(Polygon(vertices, facecolor=(1., 1., 1., .2),
                         edgecolor='#111820', linewidth=1.7, zorder=8))
    forward = np.array([math.cos(ego_pose[2]), math.sin(ego_pose[2])])
    center = vertices.mean(axis=0)
    ax.annotate('', xy=center+2*forward, xytext=center,
                arrowprops={'arrowstyle': '-|>', 'color': '#111820', 'lw': 1.3},
                zorder=9)
    ax.scatter(*ego_pose[:2], marker='x', color='#111820', s=25, zorder=10)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
    ax.set_aspect('equal', adjustable='box')
    ax.set_facecolor('#fbfcfd'); ax.grid(alpha=.16, lw=.5)
    ax.set_xlabel('ego-local x (m)', fontsize=9)
    ax.set_ylabel('ego-local y (m)', fontsize=9)
    ax.tick_params(labelsize=8)


def legend_handles(scenes=None):
    if scenes is None:
        scenes = []
    if isinstance(scenes, Scene):
        scenes = [scenes]
    modes = sorted({i for scene in scenes
                    for i in range(len(scene.valid_mask))
                    if scene.valid_mask[i] and scene.source_codes[i] != 1})
    reused = any(np.any((scene.source_codes == 1) & scene.valid_mask)
                 for scene in scenes)
    items = [Line2D([], [], color='#111820', ls='--', lw=2, label='Ego GT')]
    items += [Line2D([], [], color=REFINE_COLORS[i], lw=2, label=f'Refine {i+1}')
              for i in modes]
    if reused:
        items.append(Line2D([], [], color='#111820', ls=':', lw=2,
                            label='Stationary: GT reused (not distinct)'))
    items += [Patch(facecolor=c, alpha=.5, label=k.capitalize())
              for k, c in ACTOR_COLORS.items()]
    items += [Line2D([], [], color='#15949c', ls='--', lw=1, label='Recorded actor future'),
              Line2D([], [], color='#869099', ls=':', lw=1, label='CV estimate / past')]
    if any(scene.ignored_actor_mask.any() for scene in scenes):
        items.append(Patch(facecolor='none', edgecolor='#c52d1d',
                           label='GT-colliding actor (excluded)'))
    return items


def metadata(scene, time_s):
    step = _check_step(scene, time_s)
    visible = [a for a in scene.actors if np.isfinite(a['positions'][step]).all()]
    reused = (scene.source_codes == 1) & scene.valid_mask
    return {'file': scene.name+'.npz', 'status': scene.status,
            'status_from_audit': scene.audited, 'stationary': scene.stationary,
            'gt_audit_pass': scene.gt_valid,
            'valid_refinement_slots': (np.flatnonzero(scene.valid_mask)+1).tolist(),
            'distinct_refinement_count': int((scene.valid_mask & ~reused).sum()),
            'gt_reuse_slot_count': int(reused.sum()),
            'physics_valid_refinement_count': int(scene.physics_mask.sum()),
            'gt_collision_excluded_actor_indices': np.flatnonzero(scene.ignored_actor_mask).tolist(),
            'dynamic_actor_count': len(scene.actors),
            'dynamic_bodies_at_snapshot': len(visible),
            'estimated_bodies_at_snapshot': sum(not a['recorded'][step] for a in visible),
            'static_object_count': len(scene.statics),
            'actor_class_counts': {kind: sum(a['kind'] == kind for a in scene.actors)
                                   for kind in ('vehicle', 'pedestrian', 'bicycle')},
            'actor_ids': [a['id'] for a in scene.actors],
            'static_ids': [s['id'] for s in scene.statics],
            'encoded_lane_segment_count': len(scene.lane_quads),
            'body_snapshot_time_s': time_s, 'dt': scene.config['dt'],
            'recorded_future_frames': sum(int(a['recorded'][1:].sum()) for a in scene.actors),
            'cv_or_missing_future_frames': sum(int((~a['recorded'][1:]).sum()) for a in scene.actors)}


def _save(fig, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, facecolor='white')
    plt.close(fig)


def render_detail(scene, output, time_s=0., margin=8., labels=True):
    fig, axes = plt.subplots(1, 2, figsize=(18, 9))
    draw_scene(axes[0], scene, time_s, False, margin, labels)
    draw_scene(axes[1], scene, time_s, True, margin, labels)
    axes[0].set_title('Full encoded map + traffic participants', fontsize=13, pad=12)
    axes[1].set_title('Ego GT / valid refinements + nearby traffic', fontsize=13, pad=12)
    fig.suptitle(scene_title(scene), fontsize=15, y=.97)
    fig.legend(handles=legend_handles(scene), loc='lower center', ncol=7,
               bbox_to_anchor=(.5, .028), frameon=False, fontsize=9)
    gt_text = ('not audited' if scene.gt_valid is None else
               ('pass' if scene.gt_valid else 'failed surrogate audit; GT shown unchanged'))
    footer = (f'Body snapshot at t={time_s:.1f}s; ego body follows GT. Actors: '
              f'{len(scene.actors)}, statics: {len(scene.statics)}; GT audit: {gt_text}.\n'
              'Colored dashed: recorded actor future. Gray dotted / *: CV estimates. '
              'Red outline / !: excluded GT-colliding actor. Ego origin: rear axle.')
    fig.text(.5, .008, footer, ha='center', va='bottom', fontsize=8, color='#566370')
    fig.subplots_adjust(left=.06, right=.97, top=.89, bottom=.17, wspace=.18)
    _save(fig, output)



def render_single_view(scene, output, time_s=0., margin=8., labels=True, view='zoom'):
    """Save ONE axes for one scene (no full/zoom side-by-side composition).

    view='zoom' focuses on GT/refinements, view='full' shows map and all actors.
    """
    if view not in ('zoom', 'full'):
        raise ValueError("view must be 'zoom' or 'full'")
    fig, ax = plt.subplots(figsize=(9.5, 9.5))
    draw_scene(ax, scene, time_s, view == 'zoom', margin, labels)
    ax.set_title('GT / refinements + nearby traffic' if view == 'zoom'
                 else 'Full encoded map + traffic participants', fontsize=12, pad=12)
    fig.suptitle(scene_title(scene), fontsize=12, y=.975)
    fig.legend(handles=legend_handles(scene), loc='lower center', ncol=4,
               bbox_to_anchor=(.5, .065), frameon=False, fontsize=8)
    fig.text(.5, .012,
             f'Body snapshot at t={time_s:.1f}s; actor future: dashed=recorded, dotted=CV estimate; '
             'red outline=GT-colliding actor.',
             ha='center', va='bottom', fontsize=7.5, color='#566370')
    fig.subplots_adjust(left=.105, right=.965, top=.90, bottom=.23)
    _save(fig, output)


def _output_path(value):
    """Treat a CLI --output None/null as Python None (disable overview)."""
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() in ('none', 'null'):
        return None
    return value


def render_overview(scenes, output, time_s=0., margin=8.):
    if not scenes:
        raise ValueError('no scenes for overview')
    nrows = math.ceil(len(scenes) / 3)
    fig, axes = plt.subplots(nrows, 3, figsize=(18, nrows*5.6), squeeze=False)
    for ax, scene in zip(axes.flat, scenes):
        draw_scene(ax, scene, time_s, True, margin, labels=False, compact=True)
        ax.set_title(scene_title(scene).replace(' | ', '\n', 1) +
                     f'\n{len(scene.actors)} actors, {len(scene.statics)} static', fontsize=9, pad=9)
    for ax in list(axes.flat)[len(scenes):]:
        ax.set_visible(False)
    fig.suptitle('Ego GT / refined trajectories with traffic and encoded lanes', fontsize=15, y=.995)
    fig.legend(handles=legend_handles(scenes), loc='lower center', ncol=7,
               bbox_to_anchor=(.5, .022), frameon=False, fontsize=9)
    fig.text(.5, .006, f'Body snapshot at t={time_s:.1f}s. Solid: valid non-GT modes. '
             'Dashed: recorded actor future. Gray dotted: CV estimate. Red outline: excluded actor.',
             ha='center', fontsize=9, color='#566370')
    fig.subplots_adjust(left=.055, right=.975, top=.93, bottom=.095, wspace=.22, hspace=.45)
    _save(fig, output)


def plot(input_root, refined_root, output, per_scene_dir=None, scope='moving', time_s=0.,
         margin=8., future_mode='auto', labels=True, scene_filter=None,
         single_view='zoom'):
    output = _output_path(output)
    if output is None and not per_scene_dir:
        raise ValueError('output=None disables the overview; provide --per-scene-dir to save scene images')
    if single_view not in ('zoom', 'full'):
        raise ValueError("single_view must be 'zoom' or 'full'")
    refined_root = Path(refined_root)
    input_root = Path(input_root) if input_root is not None else refined_root
    audits = _audit_rows(refined_root)
    if audits:
        names = list(audits)
    else:
        names = [str(p.relative_to(refined_root)) for p in sorted(refined_root.rglob('*.npz'))]
    scenes = []
    for name in names:
        rel = Path(name)
        if rel.is_absolute() or '..' in rel.parts:
            raise ValueError(f'unsafe filename in refinement report: {name}')
        if scene_filter and not (scene_filter == name or scene_filter in rel.stem):
            continue
        scene = load_scene(input_root / rel, refined_root / rel, future_mode, audits.get(name))
        if scope == 'accepted' and scene.status != 'accepted':
            continue
        if scope == 'moving' and (scene.status != 'accepted' or scene.stationary):
            continue
        scenes.append(scene)
    if not scenes:
        raise ValueError('no scenes matched requested scope/filter')
    # No overview when output=None; this mode saves single-panel per-scene images.
    # When output is a filename, preserve the existing overview/two-panel behavior.
    if output is not None:
        render_overview(scenes, output, time_s, margin)
    rows = []
    if per_scene_dir:
        folder = Path(per_scene_dir)
        folder.mkdir(parents=True, exist_ok=True)
        for scene in scenes:
            filename = scene.name.replace('(', '_').replace(')', '')+'.png'
            if output is None:
                render_single_view(scene, folder / filename, time_s, margin, labels, single_view)
            else:
                render_detail(scene, folder / filename, time_s, margin, labels)
            row = metadata(scene, time_s)
            row['plot'] = filename
            rows.append(row)
            print(f'{scene.name}: {len(scene.actors)} actors, {len(scene.statics)} static, '
                  f'{int(scene.valid_mask.sum())} valid slots, {row["gt_reuse_slot_count"]} GT reuse',
                  flush=True)
        (folder / 'plot_metadata.json').write_text(json.dumps(rows, ensure_ascii=False,
                                                             indent=2), encoding='utf-8')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--npz', help='single NPZ with source features and refinement labels')
    parser.add_argument('--input-root', default=None, help='optional original NPZ root')
    parser.add_argument('--refined-root', default='/root/planner/HDP-nuplan/hdp_nuplan/data_process/refine_data/npz', help='refined NPZ root; source by default')
    parser.add_argument('--output', default=None,
                        help='overview PNG filename; use None to skip overview and save single-panel scene plots')
    parser.add_argument('--per-scene-dir', default='/root/planner/HDP-nuplan/hdp_nuplan/data_process/png', help='optional folder for per-scene images / metadata')
    parser.add_argument('--single-view', choices=('zoom', 'full'), default='zoom',
                        help='single-panel scene view when --output None (default: zoom)')
    parser.add_argument('--scope', choices=('moving', 'accepted', 'all'), default='all')
    parser.add_argument('--scene', help='filename or substring match')
    parser.add_argument('--time-s', type=float, default=0., help='ego body snapshot; full paths still shown')
    parser.add_argument('--margin-m', type=float, default=8.)
    parser.add_argument('--future-mode', choices=('auto', 'recorded', 'cv'), default='auto',
                        help='auto: recorded + marked CV; recorded: missing frames omitted; cv: CV only')
    parser.add_argument('--no-labels', action='store_true')
    args = parser.parse_args()
    args.output = _output_path(args.output)
    if not math.isfinite(args.margin_m) or args.margin_m < 0 or not math.isfinite(args.time_s):
        parser.error('margin and time must be finite; margin must be nonnegative')
    if args.npz:
        if args.output is None:
            parser.error('--npz requires a file path for --output')
        if args.input_root:
            parser.error('--input-root is only used with --refined-root')
        scene = load_scene(args.npz, future_mode=args.future_mode)
        render_detail(scene, args.output, args.time_s, args.margin_m, not args.no_labels)
        print(json.dumps(metadata(scene, args.time_s), ensure_ascii=False, indent=2))
    else:
        if not args.refined_root:
            parser.error('specify --npz or --refined-root')
        if args.output is None and not args.per_scene_dir:
            parser.error('--output None requires --per-scene-dir')
        plot(args.input_root, args.refined_root, args.output, args.per_scene_dir,
             args.scope, args.time_s, args.margin_m, args.future_mode,
             not args.no_labels, args.scene, args.single_view)


if __name__ == '__main__':
    main()
