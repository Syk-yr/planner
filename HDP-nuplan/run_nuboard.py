import os
from pathlib import Path
import tempfile
import hydra
import sys
root_path = "/home/syk/workspace/exp/simulation/closed_loop_reactive_agents/hyper_drift_planner/val14/hyper_drift_planner_nuplan/model_epoch_30_trainloss_0.0598_2026-10-20-20-29-34"
RESULT_FOLDER = root_path #+"/test_one_scenatio/hyper_drift_planner_nuplan/model_epoch_100_trainloss_0.0584_2026-04-28-10-33-12" # simulation result absolute path
env_variables = { 
    "NUPLAN_DEVKIT_ROOT": "/home/syk/workspace/Planner/nuplan-devkit",  # nuplan-devkit absolute path (e.g., "/home/user/nuplan-devkit")
    "NUPLAN_DATA_ROOT": "/mnt/F", #"/home/syk/workspace/Planner/dataset/nuplan", # "/home/syk/mini", #          nuplan dataset absolute path (e.g. "/data")
    "NUPLAN_MAPS_ROOT": "/home/syk/workspace/Planner/dataset/nuplan/maps", # nuplan maps absolute path (e.g. "/data/nuplan-v1.1/maps")
    "NUPLAN_EXP_ROOT": "/home/syk/workspace/exp", # "/home/syk/workspace/Planner/dataset/nuplan/exp", # nuplan experiment absolute path (e.g. "/data/nuplan-v1.1/exp")
    "NUPLAN_SIMULATION_ALLOW_ANY_BUILDER":"1"
}
# env_variables = { 
#     "NUPLAN_DEVKIT_ROOT": "/root/planner/nuplan-devkit",  # nuplan-devkit absolute path (e.g., "/home/user/nuplan-devkit")
#     "NUPLAN_DATA_ROOT":"/root/autodl-tmp", # "/home/syk/mini", #          nuplan dataset absolute path (e.g. "/data")
#     "NUPLAN_MAPS_ROOT": "/root/maps", # nuplan maps absolute path (e.g. "/data/nuplan-v1.1/maps")
#     "NUPLAN_EXP_ROOT": "/root/autodl-tmp/exp", # "/home/syk/workspace/Planner/dataset/nuplan/exp", # nuplan experiment absolute path (e.g. "/data/nuplan-v1.1/exp")
#     "NUPLAN_SIMULATION_ALLOW_ANY_BUILDER":"1"
# }
for k, v in env_variables.items():
    os.environ[k] = v

# Location of path with all nuBoard configs
CONFIG_PATH = '../nuplan-devkit/nuplan/planning/script/config/nuboard' # relative path to nuplan-devkit


import os
import tempfile
from pathlib import Path

LOCAL_TMP = "/home/syk/mini"
Path(LOCAL_TMP).mkdir(parents=True, exist_ok=True)

os.environ["TMPDIR"] = LOCAL_TMP
os.environ["TEMP"] = LOCAL_TMP
os.environ["TMP"] = LOCAL_TMP
tempfile.tempdir = LOCAL_TMP
print("TMPDIR =", os.environ.get("TMPDIR"))
print("tempfile.gettempdir() =", tempfile.gettempdir())
CONFIG_NAME = 'default_nuboard'

# Initialize configuration management system
hydra.core.global_hydra.GlobalHydra.instance().clear()  # reinitialize hydra if already initialized
hydra.initialize(config_path=CONFIG_PATH)

ml_planner_simulation_folder = RESULT_FOLDER
ml_planner_simulation_folder = [dp for dp, _, fn in os.walk(ml_planner_simulation_folder) if True in ['.nuboard' in x for x in fn]]

# Compose the configuration
cfg = hydra.compose(config_name=CONFIG_NAME, overrides=[
    'scenario_builder=nuplan_challenge', # nuplan',  #  set the database (same as simulation) used to fetch data for visualization
    f'simulation_path={ml_planner_simulation_folder}',  # nuboard file path(s), if left empty the user can open the file inside nuBoard
    'hydra.searchpath=[pkg://hdp_nuplan.config.scenario_filter, pkg://hdp_nuplan.config, pkg://nuplan.planning.script.config.common, pkg://nuplan.planning.script.experiments]',
    'port_number=6599'
])

from nuplan.planning.script.run_nuboard import main as main_nuboard
# Run nuBoard
main_nuboard(cfg)