import torch
import random
import numpy as np
from mmengine import fileio
import io
import os
import json

def openjson(path):
       value  = fileio.get_text(path)
       dict = json.loads(value)
       return dict

def opendata(path):
    
    npz_bytes = fileio.get(path)
    buff = io.BytesIO(npz_bytes)
    npz_data = np.load(buff)

    return npz_data

def set_seed(CUR_SEED):
    random.seed(CUR_SEED)
    np.random.seed(CUR_SEED)
    torch.manual_seed(CUR_SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_mean_loss(epoch_loss):
    """
    epoch_loss: List[Dict[str, float]]
    """
    epoch_mean_loss = {}
    if len(epoch_loss) == 0:
        return epoch_mean_loss

    for current_loss in epoch_loss:
        for key, value in current_loss.items():
            if key not in epoch_mean_loss:
                epoch_mean_loss[key] = []
            epoch_mean_loss[key].append(float(value))

    for key, values in epoch_mean_loss.items():
        epoch_mean_loss[key] = float(np.mean(values))

    return epoch_mean_loss

def get_epoch_mean_loss(epoch_loss):
    epoch_mean_loss = {}
    for current_loss in epoch_loss:
        for key, value in current_loss.items():
            if key in epoch_mean_loss:
                epoch_mean_loss[key].append(value if isinstance(value, (int, float)) else value.item())
            else:
                epoch_mean_loss[key] = [value if isinstance(value, (int, float)) else value.item()]


    for key, values in epoch_mean_loss.items():
        epoch_mean_loss[key] = np.mean(np.array(values))

    return epoch_mean_loss

def _raw_model(model):
    return model.module if hasattr(model, "module") else model


def _ema_state_dict(ema):
    if ema is None:
        return None
    if hasattr(ema, "ema"):
        return ema.ema.state_dict()
    return ema.state_dict()

def save_model(model,optimizer,scheduler,save_path, epoch,train_loss,wandb_id,ema=None,scorer=None,scorer_ema=None,):
    raw_planner = _raw_model(model)
    ckpt = {
        "epoch": epoch + 1,
        "model": raw_planner.state_dict(),
        "planner_state_dict": raw_planner.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "schedule": scheduler.state_dict() if scheduler is not None else None,
        "loss": train_loss,
        "wandb_id": wandb_id,
    }

    planner_ema_sd = _ema_state_dict(ema)
    if planner_ema_sd is not None:
        ckpt["ema_state_dict"] = planner_ema_sd
        ckpt["planner_ema_state_dict"] = planner_ema_sd

    is_scorer_ckpt = scorer is not None

    if scorer is not None:
        raw_scorer = _raw_model(scorer)
        ckpt["scorer_state_dict"] = raw_scorer.state_dict()

        scorer_ema_sd = _ema_state_dict(scorer_ema)
        if scorer_ema_sd is not None:
            ckpt["scorer_ema_state_dict"] = scorer_ema_sd

    if is_scorer_ckpt:
        epoch_name = f"scorer_epoch_{epoch + 1}_trainloss_{train_loss:.4f}.pth"
        latest_name = "latest_scorer.pth"
    else:
        epoch_name = f"model_epoch_{epoch + 1}_trainloss_{train_loss:.4f}.pth"
        latest_name = "latest.pth"

    with io.BytesIO() as f:
        torch.save(ckpt, f)
        fileio.put(f.getvalue(), f"{save_path}/{epoch_name}")
        fileio.put(f.getvalue(), f"{save_path}/{latest_name}")

def get_ckpt_dir(path: str) -> str:
    if path.endswith(".pth"):
        return os.path.dirname(path)

    return path


def resolve_ckpt_path(path: str, prefer_scorer: bool = False) -> str:
    if path.endswith(".pth"):
        return path

    if prefer_scorer:
        scorer_latest = os.path.join(path, "latest_scorer.pth")
        try:
            if fileio.exists(scorer_latest):
                return scorer_latest
        except Exception:
            pass
    return os.path.join(path, "latest.pth")


def load_ckpt(path: str, map_location="cpu", prefer_scorer: bool = False):
    ckpt_path = resolve_ckpt_path(path, prefer_scorer=prefer_scorer)
    ckpt_bytes = fileio.get(ckpt_path)

    with io.BytesIO(ckpt_bytes) as f:
        ckpt = torch.load(f, map_location=map_location)

    return ckpt


def strip_module_prefix(state_dict):
    if state_dict is None:
        return None

    cleaned = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            cleaned[k[len("module."):]] = v
        else:
            cleaned[k] = v
    return cleaned


def maybe_state_dict(obj):
    """
    Some old checkpoints may be raw state_dict.
    """
    if not isinstance(obj, dict):
        return False
    if len(obj) == 0:
        return False
    return all(torch.is_tensor(v) for v in obj.values())


def resume_model(path: str, model, optimizer, scheduler, ema, device):
    """
    Normal planner resume.
    Always load latest.pth unless user explicitly passes a .pth file.
    """
    ckpt = load_ckpt(path, map_location=device, prefer_scorer=False)

    if maybe_state_dict(ckpt):
        model_sd = ckpt
    else:
        model_sd = (
            ckpt.get("planner_state_dict", None)
            or ckpt.get("model", None)
        )

    if model_sd is None:
        raise KeyError("No planner/model state_dict found in checkpoint.")

    model_sd = strip_module_prefix(model_sd)

    # DDP-safe loading
    raw_model = _raw_model(model)
    raw_model.load_state_dict(model_sd, strict=True)

    print("Model load done")

    try:
        if optimizer is not None and ckpt.get("optimizer", None) is not None:
            optimizer.load_state_dict(ckpt["optimizer"])
            print("Optimizer load done")
    except Exception as e:
        print(f"no pretrained optimizer found: {e}")

    try:
        if scheduler is not None and ckpt.get("schedule", None) is not None:
            scheduler.load_state_dict(ckpt["schedule"])
            print("Schedule load done")
    except Exception as e:
        print(f"no schedule found: {e}")

    init_epoch = int(ckpt.get("epoch", 0)) if isinstance(ckpt, dict) else 0
    wandb_id = ckpt.get("wandb_id", None) if isinstance(ckpt, dict) else None

    try:
        ema_sd = None
        if isinstance(ckpt, dict):
            ema_sd = (ckpt.get("planner_ema_state_dict", None) or ckpt.get("ema_state_dict", None))
        if ema is not None and ema_sd is not None:
            ema_sd = strip_module_prefix(ema_sd)
            raw_ema = _raw_model(ema.ema)
            raw_ema.load_state_dict(ema_sd, strict=True)

            raw_ema.eval()
            for p in raw_ema.parameters():
                p.requires_grad_(False)
            print("ema load done")
        else:
            print("no ema shadow found")
    except Exception as e:
        print(f"no ema shadow found: {e}")

    return model, optimizer, scheduler, init_epoch, wandb_id, ema

def resume_for_scorer_training(
    path: str,
    planner,
    scorer,
    optimizer=None,
    scheduler=None,
    scorer_ema=None,
    device="cuda",
    prefer_planner_ema=True,
):
    ckpt = load_ckpt(path, map_location=device, prefer_scorer=True)

    # 1. Load planner
    if maybe_state_dict(ckpt):
        planner_sd = ckpt
    else:
        if prefer_planner_ema:
            planner_sd = (
                ckpt.get("planner_ema_state_dict", None)
                or ckpt.get("ema_state_dict", None)
                or ckpt.get("planner_state_dict", None)
                or ckpt.get("model", None)
            )
        else:
            planner_sd = (
                ckpt.get("planner_state_dict", None)
                or ckpt.get("model", None)
                or ckpt.get("planner_ema_state_dict", None)
                or ckpt.get("ema_state_dict", None)
            )

    if planner_sd is None:
        raise KeyError("No planner state_dict found in checkpoint.")

    planner_sd = strip_module_prefix(planner_sd)

    raw_planner = _raw_model(planner)
    missing, unexpected = raw_planner.load_state_dict(planner_sd, strict=False)

    print("[ScorerTrain] Planner load done")
    print(f"[ScorerTrain] planner missing keys: {len(missing)}")
    print(f"[ScorerTrain] planner unexpected keys: {len(unexpected)}")

    # 2. Load scorer if available
    has_scorer = False

    if isinstance(ckpt, dict):
        scorer_sd = ckpt.get("scorer_state_dict", None)

        if scorer_sd is None:
            scorer_sd = ckpt.get("scorer_ema_state_dict", None)

        if scorer_sd is not None:
            scorer_sd = strip_module_prefix(scorer_sd)
            missing_s, unexpected_s = scorer.load_state_dict(scorer_sd, strict=False)
            has_scorer = True

            print("[ScorerTrain] Scorer load done")
            print(f"[ScorerTrain] scorer missing keys: {len(missing_s)}")
            print(f"[ScorerTrain] scorer unexpected keys: {len(unexpected_s)}")
        else:
            print("[ScorerTrain] No scorer found in checkpoint. Initialize scorer from scratch.")

    # 3. Load scorer EMA
    if has_scorer and scorer_ema is not None and isinstance(ckpt, dict):
        try:
            scorer_ema_sd = (ckpt.get("scorer_ema_state_dict", None) or ckpt.get("scorer_state_dict", None))
            if scorer_ema_sd is not None:
                scorer_ema_sd = strip_module_prefix(scorer_ema_sd)
                raw_scorer_ema = _raw_model(scorer_ema.ema)
                raw_scorer_ema.load_state_dict(scorer_ema_sd, strict=False,)
                raw_scorer_ema.eval()
                for p in raw_scorer_ema.parameters():
                    p.requires_grad_(False)
                print("[ScorerTrain] Scorer EMA load done")
            else:
                print("[ScorerTrain] no scorer ema found")

        except Exception as e:
            print(f"[ScorerTrain] no scorer ema loaded: {e}")

    # 4. Resume scorer optimizer/scheduler only if scorer ckpt exists
    if has_scorer and isinstance(ckpt, dict):
        try:
            if optimizer is not None and ckpt.get("optimizer", None) is not None:
                optimizer.load_state_dict(ckpt["optimizer"])
                print("[ScorerTrain] Optimizer load done")
        except Exception as e:
            print(f"[ScorerTrain] optimizer not loaded: {e}")

        try:
            if scheduler is not None and ckpt.get("schedule", None) is not None:
                scheduler.load_state_dict(ckpt["schedule"])
                print("[ScorerTrain] Schedule load done")
        except Exception as e:
            print(f"[ScorerTrain] schedule not loaded: {e}")

    if has_scorer and isinstance(ckpt, dict):
        init_epoch = int(ckpt.get("epoch", 0))
        wandb_id = ckpt.get("wandb_id", None)
    else:
        init_epoch = 0
        wandb_id = None

    return planner, scorer, optimizer, scheduler, init_epoch, wandb_id, scorer_ema, has_scorer