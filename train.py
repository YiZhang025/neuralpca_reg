import os
import hydra
from hydra.core.hydra_config import HydraConfig
import torch 

from omegaconf import DictConfig
from pytorch_lightning.loggers import TensorBoardLogger, WandbLogger
from pytorch_lightning import Trainer
import pytorch_lightning as pl
from pytorch_lightning.callbacks.early_stopping import EarlyStopping
import wandb
from pathlib import Path

from models import LitDLReg, LitDLRegGroup, LitDLRegGroupRaw
from utils.misc import MyModelCheckpoint

# seed everything 
seed = 42
pl.seed_everything(seed)

import logging
log = logging.getLogger(__name__)

# parse config dir from command line!
@hydra.main(config_path="conf/molli_train", config_name="config")

def main(cfg: DictConfig) -> None:
    model_dir = HydraConfig.get().run.dir

    # use only one GPU
    gpus = None if cfg.gpu is None else 1
    if isinstance(cfg.gpu, int):
        os.environ['CUDA_VISIBLE_DEVICES'] = str(cfg.gpu)
    
    # lightning model
    print(cfg.network.type)
    if cfg.network.type == 'voxelmorph_group_raw':
        model = LitDLRegGroupRaw(**cfg)
    elif cfg.network.type == 'voxelmorph_group':
        model = LitDLRegGroup(**cfg)
    elif cfg.network.type == 'voxelmorph':
        model = LitDLReg(**cfg)
    elif cfg.network.type == 'parameterized_displacement_field':
        model = LitDLRegGroupRaw(**cfg)
    else:
        raise ValueError(f'Network type {cfg.network.type} not recognised.')

    # if continue training, load checkpoint
    if cfg.network.load_checkpoint is not None: 
        ckpt_path = cfg.network.load_checkpoint
        checkpoint_state_dict = torch.load(ckpt_path, map_location='cuda:0')['state_dict']
        # load model
        print(f'Loading main model from {ckpt_path}')
        print('Recreating state_dict')
        new_state_dict = {}
        for k, v in checkpoint_state_dict.items():
            # we only need the state_dict starts with 'model'
            if k.startswith('network') or k.startswith('mapping'):
                new_state_dict[k] = v
        model.load_state_dict(new_state_dict, strict=True)
        print('Model loaded!')

    else:
        print('No checkpoint loaded, training from scratch > . <')
    # log Lightning model summary using Hydra-configured logger
    log.info(pl.utilities.model_summary.ModelSummary(model, max_depth = -1))

    # configure loggers
    # TensorBoard logger
    tb_logger = TensorBoardLogger(model_dir, name='log')
    
    # Wandb logger with TensorBoard integration
    wandb_logger = WandbLogger(
        project="MedPhys-groupwise",  # 你的wandb项目名称
        name=f"{cfg.network.type}_{Path(model_dir).name}",  # 实验名称
        log_model=True,  # 自动记录模型
        save_dir=model_dir,
        # 从TensorBoard日志中同步数据
        sync_tensorboard=True,
        # 记录超参数
        config=dict(cfg)
    )

    # model checkpoint callback with ckpt metric logging
    ckpt_callback = MyModelCheckpoint(save_last=True,
                                      dirpath=f'{model_dir}/checkpoints/',
                                      filename='{epoch}-{val_metrics/total_loss:.3f}',
                                      monitor='val_metrics/total_loss',
                                      mode='min',
                                      save_top_k=3,
                                      verbose=True
                                      )

    trainer = Trainer(default_root_dir=model_dir,
                      logger=[tb_logger, wandb_logger],  # 使用多个logger
                      callbacks=[ckpt_callback, EarlyStopping(monitor='val_metrics/total_loss', patience=5, mode='min')],
                      accelerator='auto',
                      precision=cfg.precision,
                      inference_mode=False,
                      accumulate_grad_batches= 4,
                      **cfg.training.trainer
                      )
    # run a initialized validation before training
    trainer.validate(model)

    # run training
    trainer.fit(model)

    #trainer.validate(model, ckpt_path='best')

    # run a final validation after training on test set?
    #trainer.test(model, ckpt_path='best')

if __name__ == "__main__":
    main()
