import os
from numpy import True_
import torch
import argparse
from torch import optim
from timm.utils import ModelEma
from torch.utils.data import DataLoader, DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP

from hdp_nuplan.model.hyper_diffusion_planner import Hyper_Diffusion_Planner
from hdp_nuplan.model.hyper_drift_planner import Hyper_Drift_Planner
from hdp_nuplan.model.score_head import Mode_Scorer, PDM_Mode_Scorer, Safety_Gated_Mode_Scorer

from hdp_nuplan.utils.train_utils import set_seed, save_model, resume_model, resume_for_scorer_training, get_ckpt_dir
from hdp_nuplan.utils.normalizer import ObservationNormalizer, StateNormalizer
from hdp_nuplan.utils.lr_schedule import CosineAnnealingWarmUpRestarts
from hdp_nuplan.utils.tb_log import TensorBoardLogger as Logger
from hdp_nuplan.utils.data_augmentation import StatePerturbation
from hdp_nuplan.utils.dataset import DiffusionPlannerData
from hdp_nuplan.utils import ddp

from hdp_nuplan.train_epoch import train_epoch
from hdp_nuplan.train_drift_epoch import train_drift_epoch

def boolean(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def get_args():
    # Arguments
    parser = argparse.ArgumentParser(description='Training')
    parser.add_argument('--name', type=str, help='log name (default: "hyper-diffusion-planner-training")', default="hyper-diffusion-planner-training")
    parser.add_argument('--save_dir', type=str, help='save dir for model ckpt', default=".")

    # Data
    parser.add_argument('--train_set', type=str, help='path to train data', default=None)
    parser.add_argument('--train_set_list', type=str, help='data list of train data', default=None)

    parser.add_argument('--future_len', type=int, help='number of time point', default=40)
    parser.add_argument('--time_len', type=int, help='number of time point', default=21)

    parser.add_argument('--agent_state_dim', type=int, help='past state dim for agents', default=11)
    parser.add_argument('--agent_num', type=int, help='number of agents', default=32)

    parser.add_argument('--static_objects_state_dim', type=int, help='state dim for static objects', default=10)
    parser.add_argument('--static_objects_num', type=int, help='number of static objects', default=5)

    parser.add_argument('--lane_len', type=int, help='number of lane point', default=20)
    parser.add_argument('--lane_state_dim', type=int, help='state dim for lane point', default=12)
    parser.add_argument('--lane_num', type=int, help='number of lanes', default=70)

    parser.add_argument('--route_len', type=int, help='number of route lane point', default=20)
    parser.add_argument('--route_state_dim', type=int, help='state dim for route lane point', default=12)
    parser.add_argument('--route_num', type=int, help='number of route lanes', default=25)
    
    # DataLoader parameters
    parser.add_argument('--augment_prob', type=float, help='augmentation probability', default=0.5)
    parser.add_argument('--normalization_file_path', default='normalization.json', help='filepath of normalizaiton.json', type=str)
    parser.add_argument('--use_data_augment', default=True, type=boolean)
    parser.add_argument('--num_workers', default=20, type=int)
    parser.add_argument('--pin-mem', action='store_true', help='Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.')
    parser.add_argument('--no-pin-mem', action='store_false', dest='pin_mem', help='')
    parser.set_defaults(pin_mem=True)
    
    # Training
    parser.add_argument('--seed', type=int, help='fix random seed', default=3407)
    parser.add_argument('--train_epochs', type=int, help='epochs of training', default=500)
    parser.add_argument('--save_utd', type=int, help='save frequency', default=10)
    parser.add_argument('--batch_size', type=int, help='batch size (default: 2048)', default=2048)
    parser.add_argument('--learning_rate', type=float, help='learning rate (default: 5e-4)', default=5e-4)
    parser.add_argument('--warm_up_epoch', type=int, help='number of warm up', default=5)
    parser.add_argument('--encoder_drop_path_rate', type=float, help='encoder drop out rate', default=0.1)
    parser.add_argument('--decoder_drop_path_rate', type=float, help='decoder drop out rate', default=0.1)
    parser.add_argument('--planning_hybrid_loss', type=float, help='coefficient of planning hybrid loss (default: 0.01)', default=0.01)
    parser.add_argument('--device', type=str, help='run on which device (default: cuda)', default='cuda')
    parser.add_argument('--use_ema', default=True, type=boolean)

    # Model
    parser.add_argument('--encoder_depth', type=int, help='number of encoding layers', default=3)
    parser.add_argument('--decoder_depth', type=int, help='number of decoding layers', default=3)
    parser.add_argument('--num_heads', type=int, help='number of multi-head', default=6)
    parser.add_argument('--hidden_dim', type=int, help='hidden dimension', default=192)
    parser.add_argument('--diffusion_model_type', type=str, help='type of diffusion model prediction', choices=['v', 'x_start', 'noise', 'score'], default='x_start')
    parser.add_argument('--diffusion_supervision_type', type=str, help='type of diffusion model supervision', choices=['v', 'x_start', 'noise', 'score'], default='x_start')

    # decoder
    parser.add_argument('--predicted_neighbor_num', type=int, help='number of neighbor agents to predict [Warning] Neighbor prediction is deprecated in HDP', default=10)
    parser.add_argument('--resume_model_path', type=str, help='path to resume model', default=None)

    parser.add_argument('--use_wandb', default=False, type=boolean)
    parser.add_argument('--notes', default='', type=str)

    parser.add_argument('--drift_feature_hidden_dim', type=int, default=256)
    parser.add_argument('--drift_feature_dim', type=int, default=256)
    parser.add_argument('--planner_type', type=str, default='drift', choices=['diffusion', 'drift'])

    parser.add_argument('--drift_temp', type=float, default=20.0)
    parser.add_argument('--rec_weight', type=float, default=1.0)
    parser.add_argument('--drift_weight', type=float, default=0.05)
    parser.add_argument('--drift_rec_ratio', type=float, default=0.3)
    parser.add_argument('--temperatures', type=float, nargs='+', default=[0.02, 0.05, 0.2])
    parser.add_argument('--use_feature_drift', default=False, type=boolean)
    parser.add_argument('--soft_bog_tau', type=float, default=0.2)
    parser.add_argument('--multi_rec_mode', type=str, default="soft_bog")
    parser.add_argument('--DECODER2', type=boolean, default=True)
    parser.add_argument('--use_drift_obj', type=boolean, default=True)
    parser.add_argument('--use_bridge_prior', type=boolean, default=True)
    parser.add_argument('--prior_type', type=str, default='anchor_gaussian', help='[learned_query,anchor_gaussian,fixed_anchor,random_z]')
    
    
    parser.add_argument('--anchor_path', type=str, default='/root/planner/HDP-nuplan/hdp_nuplan/data_process/anchor_traj_20_2_astd.pt',)
    parser.add_argument('--num_modes', type=int, default=20)
    parser.add_argument('--gen_per_label', type=int, default=-1)
    parser.add_argument('--use_cfg_cond', type=boolean, default=False)
    parser.add_argument('--pred_neighbor_weight', type=float, default=0.05)
    parser.add_argument('--use_pred_neighbor', type=boolean, default=False)
    parser.add_argument('--mode_cls_weight', type=float, default=0.1)
    
    parser.add_argument('--enable_attn_dist', type=boolean, default=False)
    parser.add_argument('--enable_anchor_dist', type=boolean, default=False)
    parser.add_argument('--ARM', type=boolean, default=False)
    parser.add_argument('--arm_rec_weight', type=float, default=0.1)
    parser.add_argument('--use_top_supervision', type=boolean, default=True)
    
    parser.add_argument('--is_mode_decoder', type=boolean, default=True)
    parser.add_argument('--residual_drift_loss', type=boolean, default=True)
    
    parser.add_argument('--mode_refine_tau', type=float, default=0.2)
    parser.add_argument('--mode_uniform_weight', type=float, default=0.1)
    parser.add_argument('--mode_infer_cls_weight', type=float, default=0.25)
    parser.add_argument('--use_scence', type=boolean, default=True)
    parser.add_argument('--res_reg_weight', type=float, default=0.0)
    parser.add_argument('--detach_dit_for_score', type=boolean, default=True)
    parser.add_argument('--noise_std', type=float, default=0.1)
    parser.add_argument('--feasibility_weight', type=float, default=0.0)
    parser.add_argument('--feasibility_smooth_weight', type=float, default=1.0)
    parser.add_argument('--feasibility_forward_weight', type=float, default=2.0)
    parser.add_argument('--feasibility_forward_margin', type=float, default=0.0)

    parser.add_argument('--is_seg_decoder', type=boolean, default=True)
    parser.add_argument('--action_overlap', type=int, default=10)
    parser.add_argument('--action_len', type=int, default=20)
    parser.add_argument("--seg_tokenization",type=str,default="new_vector",choices=["new_vector","vector", "time"],)
    parser.add_argument('--consistency_weight', type=float, default=0.1)
    parser.add_argument('--assemble_method', type=str, default="linear")
    parser.add_argument('--use_ego_cond', type=boolean, default=False)

    parser.add_argument("--seg25_use_segment", type=boolean, default=True)
    parser.add_argument("--seg25_use_energy", type=boolean, default=True)
    parser.add_argument("--seg25_use_multimode", type=boolean, default=True)
    parser.add_argument("--seg25_use_anchor_noise", type=boolean, default=True)
    parser.add_argument("--seg25_softk_rec_weight", type=float, default=1.0)
    parser.add_argument("--seg25_softk_rec_temperature", type=float, default=0.1)
    parser.add_argument(
        "--seg25_loss_version", type=str, default="wta_safety_v2",
        choices=["legacy", "wta_safety_v2"],
        help="legacy reproduces existing checkpoints; wta_safety_v2 prevents mode collapse",
    )


    parser.add_argument("--use_anchor_drift", type=boolean, default=True)
    parser.add_argument("--drift_pos_topk", type=int, default=4)
    parser.add_argument("--drift_neg_topk", type=int, default=8)
    parser.add_argument("--drift_gt_pos_weight", type=float, default=2.0)
    parser.add_argument("--drift_pos_tau", type=float, default=0.2)
    parser.add_argument("--drift_neg_tau", type=float, default=0.2)

    parser.add_argument('--use_time_weight_rec', type=boolean, default=False)
    parser.add_argument('--rec_front_steps', type=int, default=30)
    parser.add_argument('--rec_tail_weight', type=float, default=0.3)

    parser.add_argument('--samples_per_anchor', type=int, default=2)
    parser.add_argument('--num_anchors', type=int, default=8)

    parser.add_argument('--use_ja', type=boolean, default=False)
    parser.add_argument('--use_post_fusion', type=boolean, default=True)
    parser.add_argument('--epoch', type=int, default=0)
    parser.add_argument('--train_scorer', type=boolean, default=False)
    parser.add_argument("--scorer_type",type=str,default="safety",choices=["gt", "pdm", "safety"],)
    parser.add_argument("--pdm_hybrid_gt_weight", type=float, default=0.0)

    # distributed training parameters
    parser.add_argument('--ddp', default=True, type=boolean, help='use ddp or not')
    parser.add_argument('--port', default='22323', type=str, help='port')
    parser.add_argument('--attn_dist_source', type=str, default="anchor")
    parser.add_argument('--attn_dist_scale', type=float, default=20.0)
    parser.add_argument('--attn_dist_clip', type=float, default=5.0)
    parser.add_argument('--neighbor_pred_num', type=int, default=10)

    args = parser.parse_args()

    args.state_normalizer = StateNormalizer.from_json(args)
    args.observation_normalizer = ObservationNormalizer.from_json(args)
    
    return args

def model_training(args):

    # init ddp
    global_rank, rank, _ = ddp.ddp_setup_universal(True, args)
    if args.planner_type == 'diffusion':
        args.name = "hyper-diffusion-planner-training"
    elif args.planner_type == 'drift':
        args.name = "hyper-drift-planner-training"
    else:
        args.name = "planner-training"

    if global_rank == 0:
        # Logging
        print("------------- {} -------------".format(args.name))
        print("Batch size: {}".format(args.batch_size))
        print("Learning rate: {}".format(args.learning_rate))
        print("Use device: {}".format(args.device))

        if args.resume_model_path is not None:
            save_path = get_ckpt_dir(args.resume_model_path)
        else:
            from datetime import datetime
            time = datetime.now().strftime("%Y-%m-%d-%H:%M:%S")

            if args.train_scorer:
                args.name = args.name + "-scorer"

            save_path = f"{args.save_dir}/training_log/{args.name}/{time}/"

        if global_rank == 0:
            os.makedirs(save_path, exist_ok=True)

        # Save args
        args_dict = vars(args)
        args_dict = {k: v if not isinstance(v, (StateNormalizer, ObservationNormalizer)) else v.to_dict() for k, v in args_dict.items() }

        from mmengine.fileio import dump
        dump(args_dict, os.path.join(save_path, 'args.json'), file_format='json', indent=4)
    else:
        save_path = None

    # set seed
    set_seed(args.seed + global_rank)

    # training parameters
    train_epochs = args.train_epochs
    batch_size = args.batch_size
    
    # set up data loaders
    aug = StatePerturbation(augment_prob=args.augment_prob, device=args.device) if args.use_data_augment else None
    train_set = DiffusionPlannerData(args.train_set, args.train_set_list, args.agent_num, args.predicted_neighbor_num, args.future_len)
    train_sampler = DistributedSampler(train_set, num_replicas=ddp.get_world_size(), rank=global_rank, shuffle=True)
    train_loader = DataLoader(train_set, sampler=train_sampler, batch_size=batch_size//ddp.get_world_size(), num_workers=args.num_workers, pin_memory=args.pin_mem, drop_last=True)
   
    if global_rank == 0:
        print("Dataset Prepared: {} train data\n".format(len(train_set)))

    if args.ddp:
        torch.distributed.barrier()

    # set up model
    planner = Hyper_Diffusion_Planner(args) if args.planner_type == 'diffusion' else Hyper_Drift_Planner(args)
    planner = planner.to(rank if args.device == 'cuda' else args.device)
    mode_scorer = None
    if args.train_scorer:
        has_scorer = False
        if args.scorer_type == "pdm":
            mode_scorer = PDM_Mode_Scorer(args).to(rank if args.device == "cuda" else args.device)
        elif args.scorer_type == "safety":
            mode_scorer = Safety_Gated_Mode_Scorer(args).to(rank if args.device == "cuda" else args.device)
        else:
            mode_scorer = Mode_Scorer(args).to(rank if args.device == "cuda" else args.device)
        planner, mode_scorer, _, _, init_epoch, wandb_id, _, has_scorer = \
            resume_for_scorer_training(args.resume_model_path, planner, mode_scorer,None,None,None,args.device,True)
        for p in planner.parameters():
            p.requires_grad_(False)
        planner.eval()
        if not has_scorer:
            init_epoch = 0
            wandb_id = None
        if args.ddp:
            mode_scorer = DDP(mode_scorer, device_ids=[rank])

        optimizer = optim.AdamW([{"params": ddp.get_model(mode_scorer, args.ddp).parameters(), "lr": args.learning_rate}])
        model_ema = ModelEma(mode_scorer, decay=0.999, device=args.device) if args.use_ema else None
        scheduler = CosineAnnealingWarmUpRestarts(optimizer, train_epochs, args.warm_up_epoch)
    else:
        if args.ddp:
            planner = DDP(planner, device_ids=[rank])
        optimizer = optim.AdamW([{'params': ddp.get_model(planner, args.ddp).parameters(), 'lr': args.learning_rate}])
        if global_rank == 0:
            print("Model Params: {}".format(sum(p.numel() for p in ddp.get_model(planner, args.ddp).parameters())))
        scheduler = CosineAnnealingWarmUpRestarts(optimizer, train_epochs, args.warm_up_epoch)
        model_ema = ModelEma(planner,decay=0.999,device=args.device,) if args.use_ema else None
        if args.resume_model_path is not None:
            print(f"Model loaded from {args.resume_model_path}")
            planner, optimizer, scheduler, init_epoch, wandb_id, model_ema = resume_model(args.resume_model_path, planner, optimizer, scheduler, model_ema, args.device)
        else:
            init_epoch = 0
            wandb_id = None
    

    if global_rank == 0:
        planner_is_ddp = args.ddp and (not args.train_scorer)
        raw_planner = ddp.get_model(planner, planner_is_ddp)

        print("Encoder Model Params: {}".format(sum(p.numel() for p in raw_planner.encoder.parameters())))
        print("Decoder Model Params: {}".format(sum(p.numel() for p in raw_planner.decoder.parameters())))
        if hasattr(raw_planner.decoder.decoder, "drift_net"):
            print("drift_net Model Params: {}".format(sum(p.numel() for p in raw_planner.decoder.decoder.drift_net.blocks.parameters())))     
        
    # logger
    wandb_logger = Logger(args.name, args.notes, args, wandb_resume_id=wandb_id, save_path=save_path, rank=global_rank) 

    if args.ddp:
        torch.distributed.barrier()

    # begin training
    for epoch in range(init_epoch, train_epochs):
        args.epoch = epoch
        if global_rank == 0:
            print(f"Epoch {epoch+1}/{train_epochs}")
        
        if args.planner_type == 'diffusion':
            train_loss, train_total_loss = train_epoch(train_loader, planner, optimizer, args, model_ema, aug)
        else:
            train_loss, train_total_loss = train_drift_epoch(train_loader, planner, optimizer, args, model_ema, aug, mode_scorer)

        if global_rank == 0:
            lr_dict = {'lr': optimizer.param_groups[0]['lr']}
            wandb_logger.log_metrics({f"train_loss/{k}": v for k, v in train_loss.items()}, step=epoch+1)
            wandb_logger.log_metrics({f"lr/{k}": v for k, v in lr_dict.items()}, step=epoch+1)
            if (epoch+1) % args.save_utd == 0:
                # save model at the end of epoch
                if args.train_scorer:
                    save_model(planner, optimizer, scheduler, save_path, epoch, train_total_loss, wandb_logger.id, ema=None, scorer=mode_scorer, scorer_ema=model_ema.ema)
                else:
                    save_model(planner, optimizer, scheduler, save_path, epoch, train_total_loss, wandb_logger.id, model_ema.ema)
                    print(f"Model saved in {save_path}\n")
                

        scheduler.step()
        train_sampler.set_epoch(epoch + 1)

if __name__ == "__main__":

    args = get_args()
    
    # Run
    model_training(args)
