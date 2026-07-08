import torch
import hydra
from hdp_nuplan.model.score_head import Mode_Scorer
from omegaconf import DictConfig, OmegaConf
import json
ckpt_path = "/home/syk/workspace/Planner/training_log/hyper-drift-planner-training/2026-05-14-segmode23_120safe_scorer/model_epoch_120_trainloss_0.0385.pth"
ckpt = torch.load(ckpt_path, map_location="cpu")
args_path="/home/syk/workspace/Planner/training_log/hyper-drift-planner-training/2026-05-14-segmode23_120safe_scorer/args.json"

def main() -> None:
    with open(args_path, "r") as f:
        args = json.load(f)

    cfg = OmegaConf.create(args)
    
    ckpt = torch.load(ckpt_path, map_location='cpu')

    if True and "scorer_ema_state_dict" in ckpt:
        scorer_state_dict = ckpt["scorer_ema_state_dict"]
    elif "scorer_state_dict" in ckpt:
        scorer_state_dict = ckpt["scorer_state_dict"]

    scorer_state_dict = {k[len("module."):] if k.startswith("module.") else k: v for k, v in scorer_state_dict.items()}
    scorer = Mode_Scorer(cfg)
    scorer.load_state_dict(scorer_state_dict, strict=True)
    print('lllllllllllllllll')

if __name__ =='__main__':
    main()