from pathlib import Path
import toml, os, sys
import numpy as np
from perqueue import PersistentQueue
from perqueue.task_classes.task import Task
from perqueue.task_classes.task_groups import (
    CyclicalGroup,
    Workflow,
    DynamicWidthGroup,
    StaticWidthGroup,
)
from perqueue.constants import DYNAMICWIDTHGROUP_KEY

### Load config file ###
config_file_path = "config.toml"  # Absolute path to Config.toml file
config = toml.load(config_file_path)

# Setup autocPaiNN workflow path
workflow = Path(config["global"]["workflow_path"])

### Setup folders at the run directory ###
run_path = Path(config["global"]["run_path"])
if not os.path.isdir(run_path):
    os.makedirs(run_path)


# Setup task directory accoring to their names in config file
if not os.path.isdir(run_path / "train"):
    os.makedirs(run_path / "train")
if not os.path.isdir(run_path / "simulate"):
    os.makedirs(run_path / "simulate")
if not os.path.isdir(run_path / "select"):
    os.makedirs(run_path / "select")
if not os.path.isdir(run_path / "labeling"):
    os.makedirs(run_path / "labeling")

### Task resources ###
# resources = "8:1:1:sm3090_devel:1h"
resources = "10:1:sm3090el9:2d"
resources2 = "40:1:xeon40el9:1d"
# Train_resources = "32:1:a100el9:2d"
Train_resources = "16:1:h200el9:2d"
Train_after_label_res = "16:1:h200el9:2d"
Simulation_resources = resources
Activelearning_resources = resources
Labeling_resources = resources2

### Starting iteration ###
# [global] restart_from_last = true: ignore start_iteration and continue after the last iteration whose
# training finished for every ensemble member (train/iter_<n>/<member>/best_model.model). The first task
# then trains iter_<n+1>, fine-tuned from iter_<n> (a half-finished iter_<n+1> resumes from its checkpoints
# via restart_latest). The value is fixed now and passed to every task, so tasks running later do not
# re-detect it while new iterations finish.
start_iteration = config["global"].get("start_iteration", 0)
restart_from_last = config["global"].get("restart_from_last", False)
if restart_from_last:
    sys.path.insert(0, str((workflow / "workflow").resolve()))
    from train import last_successful_iteration

    last = last_successful_iteration(config)
    if last is None:
        start_iteration = 0
        print(f"restart_from_last: no finished training in {run_path / 'train'}, starting a fresh run at iter_0")
    else:
        start_iteration = last + 1
        print(f"restart_from_last: last finished training is train/iter_{last}; "
              f"the first task trains iter_{start_iteration} (fine-tuned from iter_{last})")
        # iter_<n+1> is trained on the dataset including the iter_<n> labels: warn if they look incomplete
        label_dir = run_path / "labeling" / f"iter_{last}"
        missing = [r for r in config["labeling"].get("runs", {})
                   if not (label_dir / r / "dft_structures.db").exists()]
        if missing:
            print(f"WARNING: {label_dir} has no dft_structures.db for {missing}; "
                  f"iter_{start_iteration} would be trained without those labels")
    if start_iteration != config["global"].get("start_iteration", 0):
        print(f"         ([global] start_iteration = {config['global'].get('start_iteration', 0)} in the config is ignored)")
    if sys.stdin.isatty() and input("Submit? [y/N] ").strip().lower() != "y":
        sys.exit("Not submitted")

### Set Tasks ###
main_argument_train_init = {"cfg": str(config_file_path), "skip_init_train": config["train"]["skip_init_mace_train"]}
main_argument_train_after_label = {"cfg": str(config_file_path), "skip_init_train": 'false'}
main_argument = {"cfg": str(config_file_path)}
if restart_from_last:
    for a in (main_argument_train_init, main_argument_train_after_label, main_argument):
        a["start_iteration"] = start_iteration

# When continuing a run (start_iteration > 0) the first train task is a full fine-tune
# of the previous iteration's model: give it enough walltime (Train_after_label_res-like resources)
Train_init = Task(
    workflow / "workflow/train.py",
    name="Train MLP model" if start_iteration == 0 else f"Train MLP model iter {start_iteration}",
    args=main_argument_train_init,
    resources=Train_resources,
)
Train_after_label = Task(
    workflow / "workflow/train.py",
    name="Train MLP model after DFT labeling",
    args=main_argument_train_after_label,
    resources=Train_after_label_res,
)
Simulation = Task(
    workflow / "workflow/simulation.py",
    name="Run ML simulation",
    args=main_argument,
    resources=Simulation_resources,
)
Activelearning = Task(
    workflow / "workflow/al_select.py",
    name="Run active learning",
    args=main_argument,
    resources=Activelearning_resources,
)
Labeling = Task(
    workflow / "workflow/labeling.py",
    name="Run DFT labeling",
    args=main_argument,
    resources=Labeling_resources,
)

### Set Task Groups ###
# If you perform ensemble training more models are train or else one main model is trained
if "ensemble" in config["train"]:
    swg_width = len(config["train"]["ensemble"])
else:
    swg_width = 1

# Initial training of the MLP model
swg = StaticWidthGroup(Train_init, width=swg_width)

# The MLP labeling step where each structure follows each other independently
dwg_labeling = DynamicWidthGroup([Simulation, Activelearning, Labeling])

# The MLP training step where the model is trained after labeling. Here all structure needs to be finsihsed before the next training step
dwg_train = DynamicWidthGroup(Train_after_label)

# Combine the steps into a cyclical group
cg = CyclicalGroup(
    [dwg_labeling, dwg_train], max_tries=config["global"]["max_iteration"]
)

### Set Workflow ###
wf = Workflow({swg: [], cg: [swg]})

### Submit Workflow ###
with PersistentQueue() as pq:
    pq.submit(wf)
