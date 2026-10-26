"""End-to-end smoke test for the Drift sensor pipeline (CPU friendly).

Loads one real NAVSIM/OpenScene frame that has sensor blobs on disk, builds the
Drift features (3 front cameras + LiDAR + route lanes) and runs a forward pass.
"""

import os
import pickle
from pathlib import Path

DATA = "/mnt/e/code/data"
os.environ.setdefault("OPENSCENE_DATA_ROOT", DATA)
os.environ.setdefault("NUPLAN_MAPS_ROOT", f"{DATA}/maps")
os.environ.setdefault("NUPLAN_MAP_VERSION", "nuplan-maps-v1.0")

import torch

from navsim.agents.drift.drift_config import DriftConfig
from navsim.agents.drift.drift_features import DriftFeatureBuilder
from navsim.agents.drift.drift_model import DriftModel
from navsim.common.dataclasses import AgentInput, SensorConfig

blobs = Path(DATA) / "trainval_sensor_blobs/trainval"
logs = Path(DATA) / "navsim_logs/trainval"

log_pkl = logs / "2021.07.16.20.45.29_veh-35_02509_02649.pkl"
with open(log_pkl, "rb") as f:
    frames = pickle.load(f)

CAMERAS = ("CAM_F0", "CAM_L0", "CAM_R0")


def frame_ok(frame):
    return all((blobs / frame["cams"][c]["data_path"]).exists() for c in CAMERAS) and (
        blobs / frame["lidar_path"]
    ).exists()


idx = next(i for i in range(3, len(frames)) if frame_ok(frames[i]))
print(f"loaded log={log_pkl.stem} frame_idx={idx} token={frames[idx]['token']}")

config = DriftConfig()
config.image_pretrained = False
sensor_config = SensorConfig.build_front_sensors(include=[3])
print("sensors at current frame:", sensor_config.get_sensors_at_iteration(3))

agent_input = AgentInput.from_scene_dict_list(
    frames[idx - 3 : idx + 1], blobs, 4, sensor_config
)
cams = agent_input.cameras[-1]
print(
    "camera shapes:",
    {n: getattr(cams, n).image.shape for n in ("cam_f0", "cam_l0", "cam_r0")},
    "| lidar:", agent_input.lidars[-1].lidar_pc.shape,
)

features = DriftFeatureBuilder(config).compute_features(agent_input)
print("features:", {k: tuple(v.shape) for k, v in features.items()})

model = DriftModel(config).eval()
with torch.no_grad():
    out = model({key: value[None] for key, value in features.items()})
print("prediction keys:", list(out.keys()))
for k, v in out.items():
    if hasattr(v, "shape"):
        print(f"  {k}: {tuple(v.shape)}")
print("SMOKE TEST OK")
