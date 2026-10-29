import os
import hydra
from hydra.core.hydra_config import HydraConfig
import torch 
import glob
from pathlib import Path
import csv

from omegaconf import DictConfig
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning import Trainer
import pytorch_lightning as pl
from pytorch_lightning.callbacks.early_stopping import EarlyStopping

from models import LitDLReg, LitDLRegGroup, LitDLRegGroupRaw
from utils.misc import MyModelCheckpoint

# seed everything 
seed = 37
pl.seed_everything(seed)
torch.set_float32_matmul_precision('high')

import logging
log = logging.getLogger(__name__)

def find_last_checkpoint(experiment_dir):
    """在实验目录下查找last.ckpt文件"""
    checkpoint_dir = os.path.join(experiment_dir, 'checkpoints')
    if not os.path.exists(checkpoint_dir):
        return None
    
    last_ckpt = os.path.join(checkpoint_dir, 'last.ckpt')
    if os.path.exists(last_ckpt):
        return last_ckpt
    
    ckpt_files = glob.glob(os.path.join(checkpoint_dir, '*.ckpt'))
    if ckpt_files:
        ckpt_files.sort(key=lambda x: os.path.getmtime(x), reverse=True)
        return ckpt_files[0]
    
    return None

def load_model_config_from_checkpoint(checkpoint_path):
    """从checkpoint中加载模型配置"""
    if not os.path.exists(checkpoint_path):
        return None
    
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        # 尝试从checkpoint中获取配置
        if 'hyper_parameters' in checkpoint:
            return checkpoint['hyper_parameters']
        elif 'config' in checkpoint:
            return checkpoint['config']
        else:
            print("Warning: 无法从checkpoint中找到配置信息")
            return None
    except Exception as e:
        print(f"加载checkpoint配置失败: {e}")
        return None

def get_data_name_from_index(data_dir, data_index):
    """根据data_index获取具体的data名字"""
    try:
        data_path = os.path.join(data_dir, 'data')
        if os.path.exists(data_path):
            files = sorted([f for f in os.listdir(data_path) 
                          if f.endswith('.npy') or f.endswith('.nii.gz')])
            if 0 <= data_index < len(files):
                return files[data_index]
    except Exception as e:
        print(f"获取data名字失败: {e}")
    
    return f"data_{data_index}"

def save_results_to_csv(results_data, csv_path):
    """保存结果到CSV文件"""
    file_exists = os.path.exists(csv_path)
    
    with open(csv_path, 'a', newline='') as csvfile:
        # 动态获取所有字段名
        fieldnames = list(results_data.keys())
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        if not file_exists:
            writer.writeheader()
        
        writer.writerow(results_data)

def save_epoch_metrics_to_csv(epoch_metrics, csv_path, epoch):
    """保存单个epoch的指标到CSV文件"""
    # 添加epoch信息
    metrics_with_epoch = {'epoch': epoch, **epoch_metrics}
    
    file_exists = os.path.exists(csv_path)
    
    with open(csv_path, 'a', newline='') as csvfile:
        fieldnames = list(metrics_with_epoch.keys())
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        if not file_exists:
            writer.writeheader()
        
        writer.writerow(metrics_with_epoch)

def extract_metrics_from_trainer(trainer, model):
    """从trainer中提取所有可用的指标"""
    val_results = trainer.validate(model, verbose=False)
    
    if val_results and len(val_results) > 0:
        metrics = val_results[0]
        # 保存所有可用的指标，不预设字段
        return metrics
    else:
        return {}

@hydra.main(version_base="1.3", config_path="conf/oneshot_evaluation_stone", config_name="config")
def main(cfg: DictConfig) -> None:
    model_dir = HydraConfig.get().run.dir

    # use only one GPU
    gpus = None if cfg.gpu is None else 1
    if isinstance(cfg.gpu, int):
        os.environ['CUDA_VISIBLE_DEVICES'] = str(cfg.gpu)
    
    # 根据模型路径生成CSV文件名
    model_path_name = Path(model_dir).name
    csv_filename = f"{model_path_name}_results.csv"
    results_root = os.path.join(cfg.experiment_root)
    os.makedirs(results_root, exist_ok=True)
    csv_path = os.path.join(results_root, csv_filename)
    
    # 创建训练过程中的epoch指标CSV文件
    epoch_csv_filename = f"{model_path_name}_epoch_metrics.csv"
    epoch_csv_path = os.path.join(results_root, epoch_csv_filename)
    
    print(f"结果CSV文件将保存为: {csv_path}")
    print(f"Epoch指标CSV文件将保存为: {epoch_csv_path}")
    
    # 获取data名字
    data_name = get_data_name_from_index(cfg.data.train_path, cfg.data.data_index)
    print(f"使用数据: {data_name} (索引: {cfg.data.data_index})")
    
    # 查找预训练模型
    pretrained_model_path = None
    if cfg.network.load_checkpoint is not None:
        pretrained_model_path = cfg.network.load_checkpoint
    
    # 检查模型配置兼容性
    if pretrained_model_path:
        checkpoint_config = load_model_config_from_checkpoint(pretrained_model_path)
        if checkpoint_config:
            # 检查关键配置是否匹配
            current_network_type = cfg.network.type
            checkpoint_network_type = checkpoint_config.get('network', {}).get('type', 'unknown')
            
            if current_network_type != checkpoint_network_type:
                print(f"Warning: 网络类型不匹配! 当前: {current_network_type}, Checkpoint: {checkpoint_network_type}")
                print("建议使用匹配的网络类型配置")
    
    # lightning model
    print(f"使用网络类型: {cfg.network.type}")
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

    # 加载预训练模型
    if pretrained_model_path is not None and not os.path.isfile(pretrained_model_path):
        raise FileNotFoundError(f'Checkpoint does not exist: {pretrained_model_path}')
    if pretrained_model_path is not None:
        print(f'加载预训练模型: {pretrained_model_path}')
        checkpoint_state_dict = torch.load(pretrained_model_path, map_location='cpu', weights_only=False)['state_dict']
        
        new_state_dict = {}
        for k, v in checkpoint_state_dict.items():
            if k.startswith('network') or k.startswith('mapping'):
                new_state_dict[k] = v
        
        model.load_state_dict(new_state_dict, strict=True)
    else:
        print('未找到预训练模型，从头开始训练')

    # log Lightning model summary
    log.info(pl.utilities.model_summary.ModelSummary(model, max_depth=-1))

    # configure loggers
    tb_logger = TensorBoardLogger(model_dir, name='log')

    trainer = Trainer(
        default_root_dir=model_dir,
        logger=[tb_logger],
        callbacks=[
            EarlyStopping(monitor='val_metrics/total_loss', patience=10, mode='min')
        ],
        accelerator='cpu' if cfg.gpu is None else 'auto',
        precision=cfg.precision,
        inference_mode=False,
        accumulate_grad_batches=1,
        **cfg.training.trainer
    )
    
    # 运行初始验证并保存0步结果
    print("运行初始验证（0步）...")
    trainer.validate(model)
    

    # 运行one shot finetuning
    print(f"开始one shot finetuning，使用数据索引: {cfg.data.data_index}")
    trainer.fit(model)

    # test the model
    print("开始测试模型...")
    final_results = trainer.test(model)
    if final_results:
        save_results_to_csv({"case": data_name, **final_results[0]}, csv_path)

    # 从log文件夹拷贝val_metrics_all_epochs.csv并重命名
    log_dir = model_dir
    source_csv_path = os.path.join(log_dir, 'log', 'version_0', 'val_metrics_all_epochs.csv')
    target_csv_path = epoch_csv_path
    
    if os.path.exists(source_csv_path):
        import shutil
        shutil.copy2(source_csv_path, target_csv_path)
        print(f"Epoch指标已从log文件夹拷贝到: {target_csv_path}")
    else:
        print(f"Warning: 未找到源文件 {source_csv_path}")

    print(f"One shot finetuning完成! 结果保存在: {model_dir}")
    print(f"所有结果已记录到: {csv_path}")
    print(f"Epoch指标已记录到: {epoch_csv_path}")

if __name__ == "__main__":
    main() 