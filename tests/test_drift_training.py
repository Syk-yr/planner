"""Checkpoint identity, Lightning EMA resume and resolved training defaults."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import pytorch_lightning as pl
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf
from navsim.agents.drift.drift_config import DriftConfig
from navsim.agents.drift.drift_agent import DriftAgent
from navsim.agents.drift.drift_modules.drift_head import ModeDecoder23, SegModeDecoder23
from navsim.agents.drift.drift_training import DriftTrainingCallback
from navsim.agents.common.pdm_refined_target import PDMRefinedTargetBuilder
from navsim.planning.script import run_training
from navsim.planning.training.dataset import dump_feature_target_to_pickle


class TinyTrainingModule(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.agent = nn.Module()
        self.agent._model = nn.Linear(1,1,bias=False)
        nn.init.constant_(self.agent._model.weight,1.)

    def training_step(self, batch, batch_idx):
        return self.agent._model(batch[0]).square().mean()

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(),lr=.1)


class TrainingTests(unittest.TestCase):
    def test_lightning_ema_accumulation_save_and_resume(self):
        data = DataLoader(TensorDataset(torch.ones(4,1)),batch_size=1)
        with tempfile.TemporaryDirectory() as tmp:
            callback=DriftTrainingCallback()
            model=TinyTrainingModule()
            options=dict(accelerator='cpu',devices=1,logger=False,enable_checkpointing=False,
                         enable_model_summary=False,enable_progress_bar=False,accumulate_grad_batches=2,
                         default_root_dir=tmp)
            trainer=pl.Trainer(max_epochs=1,callbacks=[callback],**options)
            trainer.fit(model,train_dataloaders=data)
            self.assertEqual(trainer.global_step,2)
            expected=1.*.999+.8*.001
            expected=expected*.999+.64*.001
            torch.testing.assert_close(callback.ema.module.weight,torch.tensor([[expected]]))
            checkpoint=Path(tmp)/'resume.ckpt'
            trainer.save_checkpoint(checkpoint)
            saved=torch.load(checkpoint,weights_only=False,map_location='cpu')
            torch.testing.assert_close(saved['ema_state_dict']['_model.weight'],callback.ema.module.weight)
            resumed_callback=DriftTrainingCallback()
            resumed=TinyTrainingModule()
            next_trainer=pl.Trainer(max_epochs=2,callbacks=[resumed_callback],**options)
            next_trainer.fit(resumed,train_dataloaders=data,ckpt_path=str(checkpoint))
            self.assertEqual(next_trainer.global_step,4)
            expected=(expected*.999+.512*.001)*.999+.4096*.001
            torch.testing.assert_close(resumed_callback.ema.module.weight,torch.tensor([[expected]]))

    def test_checkpoint_anchor_normalizer_and_decoder_identity(self):
        common=dict(hidden_dim=24,num_heads=4,decoder_depth=1,num_modes=4,image_pretrained=False)
        first=ModeDecoder23(DriftConfig(**common,is_seg_decoder=False))
        state={k:v.clone() for k,v in first.state_dict().items()}
        first.load_state_dict(state,strict=True)
        wrong={k:v.clone() for k,v in state.items()}
        wrong['mode_bank'][0,0,0]+=.1
        with self.assertRaisesRegex(RuntimeError,'anchor/normalizer'):
            first.load_state_dict(wrong,strict=True)
        first=ModeDecoder23(DriftConfig(**common,is_seg_decoder=False))
        wrong={k:v.clone() for k,v in state.items()}; wrong['state_std'][0]=1.
        with self.assertRaisesRegex(RuntimeError,'anchor/normalizer'):
            first.load_state_dict(wrong,strict=True)
        seg=SegModeDecoder23(DriftConfig(**common,is_seg_decoder=True))
        with self.assertRaises(RuntimeError): seg.load_state_dict(state,strict=True)

    def test_agent_ema_selection_and_explicit_partial_initialization(self):
        cfg=DriftConfig(image_architecture='resnet18',lidar_architecture='resnet18',image_pretrained=False,
                        hidden_dim=24,num_heads=4,decoder_depth=1,num_modes=4)
        agent=DriftAgent(cfg,lr=5e-4)
        key='_model._scene_projection.bias'
        with tempfile.TemporaryDirectory() as tmp:
            state=agent.state_dict()
            ema={k:v.clone() for k,v in state.items()}; ema[key].fill_(.123)
            path=Path(tmp)/'model.pt'
            torch.save({'state_dict':state,'ema_state_dict':ema},path)
            agent._load_checkpoint(str(path))
            torch.testing.assert_close(agent.state_dict()[key],ema[key],rtol=0,atol=0)
            partial={'_transfuser_model._status_encoding.weight':torch.ones_like(agent._model._status_encoding.weight)}
            torch.save({'state_dict':partial},path)
            agent._load_checkpoint(str(path),strict=False)
            torch.testing.assert_close(agent._model._status_encoding.weight,partial[next(iter(partial))])
            cb=DriftTrainingCallback()
            trainer=SimpleNamespace(global_step=0)
            wrapper=SimpleNamespace(agent=agent)
            cb.on_fit_start(trainer,wrapper)
            trainer.global_step=1
            cb.on_train_batch_end(trainer,wrapper,None,None,0)
            # Fixed buffers survive EMA arithmetic bit-for-bit.
            agent._model.load_state_dict(cb.ema.module.state_dict(),strict=True)

    def test_training_configuration(self):
        root=Path(__file__).resolve().parents[1]
        config_dir=root/'navsim/planning/script/config/training'
        with initialize_config_dir(config_dir=str(config_dir),version_base=None):
            cfg=compose(config_name='default_training', overrides=[
                'agent=drift_agent', 'experiment_name=training_drift_agent',
                'train_test_split=navtrain', 'split=trainval', 'trainer.params.max_epochs=100', 'seed=3407',
                'cache_path=/tmp/navsim-training-test',
                'use_cache_without_dataset=True', 'force_cache_computation=False',
                'hydra.searchpath=[file://' + (root/'navsim/planning/script/config/common').as_posix() + ']'])
            baseline=compose(config_name='default_training', overrides=['agent=diffusiondrive_agent', 'train_test_split=navtrain'])
            mlp=compose(config_name='default_training', overrides=['agent=ego_status_mlp_agent', 'train_test_split=navtrain'])
        self.assertEqual(cfg.agent.lr,5e-4)
        self.assertEqual(cfg.seed,3407)
        self.assertEqual(baseline.seed,0)
        self.assertEqual(cfg.trainer.params.max_epochs,100)
        self.assertEqual(cfg.dataloader.params,baseline.dataloader.params)
        self.assertEqual(cfg.trainer.params,baseline.trainer.params)
        self.assertTrue(cfg.use_cache_without_dataset)
        self.assertFalse(cfg.force_cache_computation)
        self.assertNotIn('config',mlp.agent)
        instantiate(mlp.agent)
        self.assertNotIn('pdm_refined_cache_path', baseline.agent.config)
        self.assertTrue(cfg.agent.config.is_seg_decoder)
        self.assertEqual(cfg.agent.config.refined_supervision,'multimodal')
        parsed=instantiate(cfg.agent.config)
        self.assertEqual(parsed.train_epochs,cfg.trainer.params.max_epochs)
        self.assertEqual(parsed.warm_up_epoch,5)
        self.assertTrue(parsed.use_matched_loss and parsed.use_refine and parsed.use_bridge_prior)
        # Segment tiling is a constraint only for the segmented generator.
        DriftConfig(is_seg_decoder=False,action_len=17,action_overlap=8)
        with self.assertRaisesRegex(ValueError,'tile'):
            DriftConfig(is_seg_decoder=True,action_len=17,action_overlap=8)
        for removed in ('bev_token_grid','abs_drift_gate_strength','drift_rec_ratio','mode_refine_tau','mode_uniform_weight'):
            self.assertFalse(hasattr(parsed,removed),removed)

    def test_shared_entry_reads_drift_cache_and_forwards_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            config=DriftConfig(image_pretrained=False,refined_supervision='multimodal',
                               pdm_refined_cache_path=tmp)
            with patch('navsim.agents.drift.drift_agent.DriftModel',return_value=nn.Linear(1,1)):
                agent=DriftAgent(config,lr=5e-4)
            features={'camera_feature':torch.zeros(3,2,2),'route_lanes':torch.zeros(25,20,4)}
            targets={'trajectory':torch.zeros(8,3),'trajectory_drift':torch.zeros(40,3)}
            refined=PDMRefinedTargetBuilder(config)._empty_target(8)
            builders=agent.get_feature_builders()+agent.get_target_builders()
            for split in ('train','val'):
                path=Path(tmp)/split/(split+'-token')
                path.mkdir(parents=True)
                for builder,payload in zip(builders,(features,targets,refined)):
                    dump_feature_target_to_pickle(path/(builder.get_unique_name()+'.gz'),payload)
            cfg=OmegaConf.create(dict(seed=3407,output_dir=tmp,agent={},cache_path=tmp,
                use_cache_without_dataset=True,force_cache_computation=False,
                train_logs=['train'],val_logs=['val'],
                dataloader={'params':{'batch_size':1,'num_workers':0}},trainer={'params':{}},
                ckpt_path=str(Path(tmp)/'resume.ckpt')))
            for mode in ('none','multimodal'):
                with self.subTest(mode=mode), \
                     patch.object(run_training,'instantiate',return_value=agent), \
                     patch.object(run_training,'build_datasets',side_effect=AssertionError('cache-only')), \
                     patch.object(run_training.pl,'Trainer') as trainer:
                    config.refined_supervision=mode
                    run_training.main.__wrapped__(cfg)
                    fit=trainer.return_value.fit.call_args.kwargs
                    self.assertEqual(fit['ckpt_path'],cfg.ckpt_path)
                    for split,key in [('train','train_dataloaders'),('val','val_dataloaders')]:
                        self.assertEqual(fit[key].dataset.tokens,[split+'-token'])
                        actual_features,actual_targets=next(iter(fit[key]))
                        self.assertEqual(actual_features['route_lanes'].shape,(1,25,20,4))
                        self.assertEqual(actual_targets['trajectory_drift'].shape,(1,40,3))
                        self.assertEqual('refined_trajectories_drift' in actual_targets,mode=='multimodal')


if __name__=='__main__': unittest.main()
