import torch
import os
import glob
import numpy as np
import imageio
import time
import pandas as pd
import nibabel as nib
from PIL import Image
import scipy
from tqdm import tqdm

from pytorch_lightning import LightningModule
# the following is renamed to Logger?
from pytorch_lightning.loggers.logger import merge_dicts
from torch.optim import Adam
from torch.utils.data import DataLoader

from core.transformations import warp
from core.utils import interpolate_nd
from models.utils import get_network, get_loss_fn, get_datasets, get_mapping_network, get_map_loss_fn
from utils.metrics import measure_metrics, pca_metric
from utils.misc import worker_init_fn
from utils.visualise import visualise_groupwise_results, visualize_groupwise_results_per_baseline, visualise_mapping_results

import torch.nn.functional as F

class LitDLRegGroupRaw(LightningModule):
    """ DL registration base Lightning module"""
    def __init__(self, *args, **kwargs):
        super(LitDLRegGroupRaw, self).__init__()
        
        self.save_hyperparameters()
        self.train_dataset, self.val_dataset = get_datasets(self.hparams)

        data_shape = self.train_dataset[0]['src'].shape[0]
        
        if self.hparams.network.type == 'parameterized_displacement_field':
            self.hparams.network.config.num_images = data_shape
        else:
            self.hparams.network.config.inchannel = data_shape
        
        self.network = get_network(self.hparams)

        

        # get registration loss function
        self.sim_loss_fn, self.reg_loss_fn, self.groupwise_loss_fn, self.cyclic_loss_fn = get_loss_fn(self.hparams)
        # get the relaxation loss function
        #self.relax_loss_fn = get_map_loss_fn(self.hparams)
        # to adapt pl 2.0
        self.validation_step_metrics= []
        self.test_step_metrics = []
        # initialise dummy best metrics results for initial logging
        self.hparam_metrics = {f'hparam_metrics/{m}': 0.0 for m in self.hparams.hparam_metrics}
 
    def on_fit_start(self):
        # log dummy initial hparams w/ best metrics (for tensorboard HPARAMS tab)
        self.logger.log_hyperparams(self.hparams, metrics=self.hparam_metrics)

    def train_dataloader(self):
        return DataLoader(self.train_dataset,
                          batch_size=self.hparams.data.batch_size,
                          shuffle=self.hparams.data.shuffle,
                          num_workers=self.hparams.data.num_workers,
                          pin_memory=self.on_gpu,
                          worker_init_fn=worker_init_fn
                          
                          )

    def val_dataloader(self):
        return DataLoader(self.val_dataset,
                          batch_size=1,
                          shuffle=False,
                          num_workers=self.hparams.data.num_workers,
                          pin_memory=self.on_gpu,
                          worker_init_fn=worker_init_fn,
                        
                          )
    
    def test_dataloader(self):
        return DataLoader(self.val_dataset,
                          batch_size=1,
                          shuffle=False,
                          num_workers=self.hparams.data.num_workers,
                          pin_memory=self.on_gpu,
                          worker_init_fn=worker_init_fn,                        
                          )
    
    def configure_optimizers(self):
        optimizer = Adam(self.parameters(), lr=self.hparams.training.lr) # check the parameters to be trained

        if self.hparams.training.lr_decay_step:
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer,
                                                        step_size=self.hparams.training.lr_decay_step,
                                                        gamma=0.9,
                                                        last_epoch=-1)
            return [optimizer], [scheduler]
        else:
            return [optimizer]

    def forward(self, src):
        # pure network forward pass
        out = self.network(src)
        return out



    def inference(self, batch):
        """ Forward pass and warping source image """
        # Registration Part
        src = batch['src'] # [B, length, *size]
        src_ref = batch['src_ref'] # [B, length, *size]



        out = self.forward(src) # [B, ndim*length, *size]
        
        # Thus, we need to reshape the output and input for warp
        src = src.permute(1,0,2,3) # now only 2D case... # src shape [length,batch_where should be 1,]
        src_ref = src_ref.permute(1,0,2,3) # [length,1, *size]

        out[-1] = out[-1].reshape(src.shape[0], -1, src.shape[2], src.shape[3]) #[length, ndim (2), *size]
        # out is not a dict but a list

        warped_src = warp(src, out[-1])  # TODO: use warp_fn() with shared grid
        if src.shape[2] != src_ref.shape[2]:
            out_rescaled = F.interpolate(out[-1], size=src_ref.shape[2:], mode='bilinear', align_corners=True)
        else:
            out_rescaled = out[-1]
        warped_src_ref = warp(src_ref, out_rescaled)
        # warped_src [length,1, *size] 
        warped_src = warped_src.permute(1,0,2,3) # [batch, length, *size]
        warped_src_ref = warped_src_ref.permute(1,0,2,3) # [batch, length, *size]
        # seg if batch has seg
        if 'src_seg' in batch:
            warped_src_seg = warp(batch['src_seg'].permute(1,0,2,3), out[-1]).permute(1,0,2,3) # [batch, length, *size]
            return {'disp': out, 'warped_src': warped_src, 'warped_src_ref': warped_src_ref,
                    'warped_src_seg': warped_src_seg
                    }
        
        if self.hparams.data.name == 'b1_groupwise_oneshot':
            magIms = batch['magIms'].permute(1,0,2,3) # [length,1, *size]
            realIms = batch['realIms'].permute(1,0,2,3) # [length,1, *size]
            imagIms = batch['imagIms'].permute(1,0,2,3) # [length,1, *size]
            phaseIms = batch['phaseIms'].permute(1,0,2,3) # [length,1, *size]

            warped_magIms = warp(magIms, out[-1]).permute(1,0,2,3) # [batch, length, *size]
            warped_realIms = warp(realIms, out[-1]).permute(1,0,2,3) # [batch, length, *size]
            warped_imagIms = warp(imagIms, out[-1]).permute(1,0,2,3) # [batch, length, *size]
            warped_phaseIms = warp(phaseIms, out[-1]).permute(1,0,2,3) # [batch, length, *size]

            return {'disp': out, 'warped_src': warped_src, 'warped_src_ref': warped_src_ref,
                    'warped_magIms': warped_magIms, 'warped_realIms': warped_realIms, 'warped_imagIms': warped_imagIms, 'warped_phaseIms': warped_phaseIms
                    }
        
        if self.hparams.data.name == 'asl_groupwise_oneshot':
            img = batch['img'].permute(1,0,2,3) # [length,1, *size]
            real = batch['real'].permute(1,0,2,3) # [length,1, *size]
            imag = batch['imag'].permute(1,0,2,3) # [length,1, *size]
            phs = batch['phs'].permute(1,0,2,3) # [length,1, *size]

            warped_magIms = warp(img, out[-1]).permute(1,0,2,3) # [batch, length, *size]
            warped_realIms = warp(real, out[-1]).permute(1,0,2,3) # [batch, length, *size]
            warped_imagIms = warp(imag, out[-1]).permute(1,0,2,3) # [batch, length, *size]
            warped_phaseIms = warp(phs, out[-1]).permute(1,0,2,3) # [batch, length, *size]
            return {'disp': out, 'warped_src': warped_src, 'warped_src_ref': warped_src_ref,
                    'img_r': warped_magIms, 'real_r': warped_realIms, 'imag_r': warped_imagIms, 'phs_r': warped_phaseIms
                    }

        else:
    
            return {'disp': out, 'warped_src': warped_src, 'warped_src_ref': warped_src_ref,
                }

    def implicit_template(self, batch, outputs):
        """ Calculate implicit template from warped source images """
        warped_src = outputs['warped_src']
        src = batch['src']
        length = src.shape[1]
        #print(length//2)
        if self.hparams.network.template == 'raw_mean':
            return src.mean(1, keepdim=True)
        elif self.hparams.network.template == 'warped_mean':
            return warped_src.mean(1, keepdim=True)
        elif self.hparams.network.template == 'baseline_1':
            return src[0,0].unsqueeze(0).unsqueeze(0)
        elif self.hparams.network.template == 'baseline_2':
            return src[0,length//2].unsqueeze(0).unsqueeze(0)
        elif self.hparams.network.template == 'baseline_last':
            return src[0,-1].unsqueeze(0).unsqueeze(0)
        elif self.hparams.network.template == 'warped_pca':
            raise NotImplementedError
        
        
        # we first consider the 
        # implicit template is the average of warped source images

    def loss_fn(self, outputs, batch):
        ### Registration part

        warped_src = outputs['warped_src'] #[1, length, *size]
        disp = outputs['disp'][-1]
        template = self.implicit_template(batch, outputs)
        # if 'SAT' is in the data subj_id
        #if 'SAT' in batch['subj_id'][0]:
            #print('now we are in the SAT case')
            #template = batch['src'][0,1].unsqueeze(0).unsqueeze(0)
        

        losses = {}
        warped_src = warped_src.permute(1,0,2,3) # [length,1, *size]
        template = template.permute(1,0,2,3) # [length,1, *size]
        template = template.repeat(warped_src.shape[0],1,1,1) # [length, 1, *size]
        # (dis-)similarity loss
        sim_loss = self.sim_loss_fn(warped_src,template) * self.hparams.loss.sim_loss.weight
        losses['sim_loss'] = sim_loss
        loss = sim_loss

        # groupwise loss
        if self.groupwise_loss_fn:
            groupwise_loss = self.groupwise_loss_fn(warped_src) * self.hparams.loss.groupwise_loss.weight
            losses['groupwise_loss'] = groupwise_loss
            loss = loss + groupwise_loss
        # regularisation loss
        if self.reg_loss_fn:
            reg_loss = self.reg_loss_fn(disp) * self.hparams.loss.reg_loss.weight
            losses['reg_loss'] = reg_loss
            loss = loss + reg_loss
        if self.cyclic_loss_fn:
            cyclic_loss = self.cyclic_loss_fn(disp) * self.hparams.loss.cyclic_loss.weight
            losses['cyclic_loss'] = cyclic_loss
            loss = loss + cyclic_loss
        

        return loss, losses

    def forward_and_loss(self, batch):
        """ Forward pass inference + compute loss """
        outputs = self.inference(batch)
        loss, losses = self.loss_fn(outputs, batch)
        return loss, losses, outputs

    def training_step(self, batch, batch_idx):
        train_loss, train_losses, train_outputs = self.forward_and_loss(batch)
        self._log_train_metrics(batch, train_loss, train_losses, train_outputs)
        self._log_train_visual(batch_idx, batch, train_outputs)
        return train_loss

    def _log_train_metrics(self, batch, train_loss, train_losses, train_outputs):
        self.log('train_loss/total_loss', train_loss)
        self.log_dict({f'train_loss/{k}': loss for k, loss in train_losses.items()})

        # (optional) log training metrics at validation epochs
        if self.hparams.training.log_train_metrics:
            if (self.current_epoch+1) % self.hparams.training.trainer.check_val_every_n_epoch == 0:
                with torch.no_grad():
                    train_metrics = self._measure_metrics(batch, train_outputs['disp'][-1])
                train_metrics = {f'train_metrics/{k}': metric for k, metric in train_metrics.items()}
                self.log_dict(train_metrics, on_step=False, on_epoch=True)  # epoch accumulated

    def _log_train_visual(self, batch_idx, batch, train_outputs):
        # (optional) log training visuals at validation epochs
        if self.hparams.training.log_train_visual:
            if batch_idx == 0 and (self.current_epoch+1) % self.hparams.training.log_visual_every_n_epoch == 0 or self.current_epoch == 0:
                self._log_visual(batch, batch_idx, train_outputs, stage='train')
                #self._log_visual_mapping(batch, batch_idx, train_outputs, stage='train')

    def validation_step(self, batch, batch_idx):
        with torch.no_grad():
            for k, x in batch.items():
                # 2D: cardiac-only (1, N_slices, H, W) -> (N_slices, 1, H, W)
                # 3D: (1, 1, D, H, W)
                # excluding the first one which is the name
                if k == 'subj_id': # this will still work fine for OASIS
                    continue
                #batch[k] = x.transpose(0, 1) # no need in 
            val_loss, val_losses, val_outputs = self.forward_and_loss(batch)

        # 将 loss 张量转换为 Python float，避免后续 merge_dicts 中使用 statistics.mean 报错
        val_losses = {k: float(loss.detach().cpu()) for k, loss in val_losses.items()}
        val_metrics = self._measure_metrics(batch, val_outputs['disp'][-1])
        self._log_validation_visual(batch_idx, batch, val_outputs)

        # TODO: save all val results in one run and according to their names
        # if the current epoch is the final epoch, save all the results in the validation set
        if self.hparams.training.log_pca_metric:
            self._log_validation_ablation(batch_idx, batch, val_outputs)

        total_loss_scalar = float(val_loss.detach().cpu())
        step_metrics = {'total_loss': total_loss_scalar, **val_losses, **val_metrics}
        self.validation_step_metrics.append(step_metrics)
        #print(val_metrics)
        return step_metrics

    # validation_epoch_end is deprecated now in pl 2.0
    def on_validation_epoch_end(self):
        """ Process and log accumulated validation results in one epoch """
        # we can opt to save the val metrics in the log folder for future use:
        torch.save(self.validation_step_metrics, f'{self.logger.log_dir}/val_metrics_{self.current_epoch}.pt')
        val_metrics_epoch = merge_dicts(self.validation_step_metrics)
        val_metrics_std_epoch = merge_dicts(self.validation_step_metrics, default_func=np.std)
        #val_metrics_epoch = torch.stack(self.validation_step_metrics).mean()  # default merge by taking mean
        self.log_dict({f'val_metrics/{k}': metric for k, metric in val_metrics_epoch.items()})
        self.log_dict({f'val_metrics_std/{k}': metric for k, metric in val_metrics_std_epoch.items()})
        
        # 添加epoch信息到指标中
        val_metrics_with_epoch = {'epoch': self.current_epoch, **val_metrics_epoch}
        
        # 保存到统一的CSV文件中，每个epoch作为一行
        csv_path = f'{self.logger.log_dir}/val_metrics_all_epochs.csv'
        df_new = pd.DataFrame([val_metrics_with_epoch])
        
        if os.path.exists(csv_path):
            # 如果文件存在，追加新行
            df_existing = pd.read_csv(csv_path)
            df_combined = pd.concat([df_existing, df_new], ignore_index=True)
            df_combined.to_csv(csv_path, index=False)
        else:
            # 如果文件不存在，创建新文件
            df_new.to_csv(csv_path, index=False)
        
        # 同时保存单个epoch的CSV（保持原有功能）
        df = pd.DataFrame([val_metrics_epoch])
        df.to_csv(f'{self.logger.log_dir}/val_metrics_{self.current_epoch}.csv', index=False)
        
        # print the val metrics
        #print(val_metrics_epoch)


        """Calculate PCA metric if ablation is turned on"""
        if self.hparams.training.log_pca_metric:
            pca_metrics, raw_data = pca_metric(self.logger.log_dir, self.current_epoch,
                                     crop_ratio= 0.7, pca_order = 4)
            self.log_dict({f'pca_metrics/{k}': metric for k, metric in pca_metrics.items() if 'var' not in k})
            self.log_dict({f'pca_metrics_var/{k}': metric for k, metric in pca_metrics.items() if 'var' in k})
        
        # save the raw data into the same log dir
        # create the folder of raw pca data
            torch.save(raw_data, f'{self.logger.log_dir}/pca_raw_stats_{self.current_epoch}.pt')
        # update hparams metrics
        self.hparam_metrics = {f'hparam_metrics/{k}': val_metrics_epoch[k] for k in self.hparams.hparam_metrics}
        self.validation_step_metrics.clear()  # free memory

    def _log_validation_ablation(self, batch_idx, batch, outputs):
        # say, if we are running a 'final' experiments, we want to save the results of all batches in the validation/test set
        # this will be controlled by a hyperparameter in yaml.
        # print the current epoch
        # since the batchsize is always one in the experiments, we can easily save the visual with the name of the subject
        #print(self.current_epoch)
        batch_name = batch['subj_id'][0]
        vis_data = {k: batch[k].cpu().numpy() for k in ['src']}
        #src = batch['src'].cpu().numpy()
        #print(outputs.keys())
        vis_data['warped_src'] = outputs['warped_src'].detach().cpu().numpy()
        #vis_data['src'] = src
        # create the folder of current epoch
        if not os.path.exists(f'{self.logger.log_dir}/{self.current_epoch}'):
            os.mkdir(f'{self.logger.log_dir}/{self.current_epoch}')
        torch.save(vis_data, f'{self.logger.log_dir}/{self.current_epoch}/{batch_name}.pt')
        # save warped src ref to nii.gz and warped src seg to nii.gz


    def _log_validation_visual(self, batch_idx, batch, val_outputs):
        # a minor change on the visualisation number, now we expand it into whole validation set for a while.
        if (((self.current_epoch+1) % self.hparams.training.log_visual_every_n_epoch == 0)) and (batch_idx == 0) or self.current_epoch == 0:
            self._log_visual(batch, batch_idx, val_outputs, stage='val')
            #self._log_visual_mapping(batch, batch_idx, val_outputs, stage='val')

    def _log_test_visual(self, batch_idx, batch, test_outputs):
        # a minor change on the visualisation number, now we expand it into whole validation set for a while.
            self._log_visual(batch, batch_idx, test_outputs, stage='test')
            #self._log_visual_mapping(batch, batch_idx, test_outputs, stage='test')
    # current visualization relies on segmentation mask:
    #  - target segmentation mask type is unknown... needs checking

    def test_step(self, batch, batch_idx):
        with torch.no_grad():
            for k, x in batch.items():
                # 2D: cardiac-only (1, N_slices, H, W) -> (N_slices, 1, H, W)
                # 3D: (1, 1, D, H, W)
                # excluding the first one which is the name
                if k == 'subj_id': # this will still work fine for OASIS
                    continue
                #batch[k] = x.transpose(0, 1) # no need in 
            test_loss, test_losses, test_outputs = self.forward_and_loss(batch)

        # 同样将 test loss 转成 Python float，保证 merge_dicts / statistics.mean 能正常工作
        test_losses = {k: float(loss.detach().cpu()) for k, loss in test_losses.items()}
        test_metrics = self._measure_metrics(batch, test_outputs['disp'][-1])
        #self._log_test_visual(batch_idx, batch, test_outputs)

        if self.hparams.training.log_pca_metric:
            self._log_validation_ablation(batch_idx, batch, test_outputs)

        # T1 Mapping with SD estimation: we need to load: 1. warped_src_ref, 2. src_ref, 3. tvec
        # batch data should be converted into numpy

        src_ref = batch['src_ref'].squeeze(0).cpu().numpy().transpose(1,2,0) # size, l 
        warped_src_ref = test_outputs['warped_src_ref'].squeeze(0).cpu().numpy().transpose(1,2,0) #  size,l

        total_test_loss_scalar = float(test_loss.detach().cpu())
        step_test_metrics = {'total_loss': total_test_loss_scalar, **test_losses, **test_metrics}
        self.test_step_metrics.append(step_test_metrics)
        #print(val_metrics)

        src_ref = batch['src_ref'].squeeze(0).cpu().numpy().transpose(1,2,0) # size, l 
        warped_src_ref = test_outputs['warped_src_ref'].squeeze(0).cpu().numpy().transpose(1,2,0) #  size,l
        if 'molli' in self.hparams.data.name and self.hparams.data.fitting:
            tvec = batch['tvec'].squeeze(0).cpu().numpy()
            #save warped_src_ref, raw_pmap, tvec, and batch_idx into a dict and torch save it for cluster calculation
            torch.save({'warped_src_ref': warped_src_ref, 'tvec': tvec, 'batch_idx': batch_idx}, f'{self.logger.log_dir}/test_tomap_{batch_idx}.pt')
            start = time.time()
            #print('now start to map orig')
            #orig_t1_err = self._map(src_ref, tvec, batch_idx, 'orig')
            print('now start to map registered')
            registered_t1_err = self._map(warped_src_ref, tvec, batch_idx, 'registered')
            end = time.time()
            print(f"Time for T1 mapping: {end-start} secs")
            #print(f"Orig T1 error: {np.mean(orig_t1_err)}")
            print(f"Registered T1 error: {np.mean(registered_t1_err)}")
        return step_test_metrics

    def on_test_epoch_end(self):
        """ Process and log accumulated validation results in one epoch """
        # we can opt to save the val metrics in the log folder for future use:
        torch.save(self.test_step_metrics, f'{self.logger.log_dir}/test_metrics_{self.current_epoch}.pt')
        test_metrics_epoch = merge_dicts(self.test_step_metrics)
        test_metrics_std_epoch = merge_dicts(self.test_step_metrics, default_func=np.std)
        #val_metrics_epoch = torch.stack(self.validation_step_metrics).mean()  # default merge by taking mean
        self.log_dict({f'test_metrics/{k}': metric for k, metric in test_metrics_epoch.items()})
        self.log_dict({f'test_metrics_std/{k}': metric for k, metric in test_metrics_std_epoch.items()})

        """Calculate PCA metric if ablation is turned on"""
        self.test_step_metrics.clear()  # free memory


    def _log_visual(self, batch, batch_idx, outputs, stage='val'):
        vis_data = {k: batch[k].cpu().numpy() for k in ['tar', 'src','src_ref']}
        if self.hparams.data.name == 'b1_groupwise_oneshot':
            save_data = {k: outputs[k].detach().cpu().numpy() for k in ['warped_magIms', 'warped_realIms', 'warped_imagIms', 'warped_phaseIms']}
        elif self.hparams.data.name == 'asl_groupwise_oneshot':
            save_data = {k: outputs[k].detach().cpu().numpy() for k in ['img_r', 'real_r', 'imag_r', 'phs_r']}
        else:
            save_data = {k: outputs[k].detach().cpu().numpy() for k in ['warped_src_ref']}
        disp = outputs['disp'][-1].detach().cpu()
        subj_id = batch['subj_id'][0]
        #src_seg = batch['src_seg'].cpu()
        #with torch.no_grad():
            #vis_data['warped_src_seg'] = warp(src_seg, disp, interp_mode='nearest').numpy()
        vis_data['disp'] = disp.numpy()
        vis_data['warped_src'] = outputs['warped_src'].detach().cpu().numpy()
        vis_data['warped_src_ref'] = outputs['warped_src_ref'].detach().cpu().numpy()
        if stage == 'val':
            torch.save(vis_data, f'{self.logger.log_dir}/{self.global_step}_visual_batch_{batch_idx}.pt')
        # save nii gz file for visualization
        warped_src_ref = outputs['warped_src_ref'].detach().cpu().numpy()[0]#.transpose(2,0,1)
        if 'warped_src_seg' in outputs:
            warped_src_seg = outputs['warped_src_seg'].detach().cpu().numpy()[0].transpose(2,0,1)
        else:
            warped_src_seg = None
        warped_src_ref_nii = nib.Nifti1Image(warped_src_ref, np.eye(4))
        nib.save(warped_src_ref_nii, f'{self.logger.log_dir}/{self.current_epoch}_{batch_idx}_warped_src_ref.nii.gz')
        if warped_src_seg is not None:
            warped_src_seg_nii = nib.Nifti1Image(warped_src_seg, np.eye(4))
            nib.save(warped_src_seg_nii, f'{self.logger.log_dir}/{self.current_epoch}_{batch_idx}_warped_src_seg.nii.gz')
        #fig = visualise_groupwise_results(vis_data, axis=2)
        #self.logger.experiment.add_figure(f'{stage}_visual_{batch_idx}', fig, global_step=self.global_step, close=True)
        # save separate visualisation for each batch in a folder
        if not os.path.exists(f'{self.logger.log_dir}/{self.current_epoch}'):
            os.mkdir(f'{self.logger.log_dir}/{self.current_epoch}')
        #fig_list = []
        for baseline in range(vis_data['tar'].shape[1]):
            fig = visualize_groupwise_results_per_baseline(vis_data, baseline=baseline)
            
            #self.logger.experiment.add_figure(f'{stage}_visual_{batch_idx}_baseline_{baseline}', fig, global_step=self.global_step, close=True)
            fig.savefig(f'{self.logger.log_dir}/{self.current_epoch}/{stage}_{batch_idx}_baseline_{baseline}.png')
            #fig = imageio.imread(f'{self.logger.log_dir}/{self.current_epoch}/{stage}_{batch_idx}_baseline_{baseline}.png')
            #fig_list.append(fig)
        # create a gif from the list of figures
        #imageio.mimsave(f'{self.logger.log_dir}/{self.current_epoch}/{stage}_{batch_idx}.gif', fig_list, duaration=500)
        img, *imgs = [Image.open(f) for f in glob.glob(f'{self.logger.log_dir}/{self.current_epoch}/{stage}_{batch_idx}_baseline_*.png')]
        img.save(fp=f'{self.logger.log_dir}/{self.current_epoch}/{subj_id[:-4]}_{stage}_{batch_idx}.gif', format='GIF', append_images=imgs,
                    save_all=True, duration=100, loop=0)
        # save warped srf ref as registered images using scipy io
        # Optional debug export can be added here if needed.
        if False:
            if stage == 'val':
                save_data_mat = dict()
                for k, x in save_data.items():
                    # squeeze the first dimension and permute (2,0,1)
                    x = x.squeeze(0).transpose(1,2,0)
                    save_data_mat[k] = x
                    # save the registered images into a single mat file. as 
                scipy.io.savemat(f'{self.hparams.register_save_path}/{subj_id[:-4]}_registered.mat', save_data_mat)

    def _log_visual_mapping(self, batch, batch_idx, outputs, stage='val'):
        vis_data = {k: batch[k].cpu().numpy() for k in ['tar', 'src','src_ref']}
        pmap = outputs['pmap'].detach().cpu()
        warped_src_ref = outputs['warped_src_ref'].detach().cpu()
        vis_data['warped_src_ref'] = warped_src_ref.numpy()
        vis_data['pmap'] = pmap
        if stage == 'val':
            torch.save(vis_data, f'{self.logger.log_dir}/{self.global_step}_mapping_visual_batch_{batch_idx}.pt')
        fig = visualise_mapping_results(vis_data, axis=2)
        self.logger.experiment.add_figure(f'{stage}_mapping_visual_{batch_idx}', fig, global_step=self.global_step, close=True)

    def _log_visual_with_seg(self, batch, outputs, stage='val'):
        vis_data = {k: batch[k].cpu().numpy() for k in ['tar', 'src', 'tar_seg', 'src_seg']}
        disp = outputs['disp'][-1].detach().cpu()
        src_seg = batch['src_seg'].cpu()
        with torch.no_grad():
            vis_data['warped_src_seg'] = warp(src_seg, disp, interp_mode='nearest').numpy()
        vis_data['disp'] = disp.numpy()
        vis_data['warped_src'] = outputs['warped_src'].detach().cpu().numpy()

        fig = visualise_groupwise_results(vis_data, axis=2)
        self.logger.experiment.add_figure(f'{stage}_visual', fig, global_step=self.global_step, close=True)


    def _measure_metrics(self, batch, disp):
        #print(batch.keys())
        metric_data = {k: x.detach().cpu() for k, x in batch.items() if ((k != 'tvec') and (k != 'subj_id'))}
        disp = disp.detach().cpu()
        metric_data['disp'] = disp

        # match size with disp (for multi-resolution)
        for k, x in metric_data.items():
            if x.shape[2:] != disp.shape[2:]:
                metric_data[k] = interpolate_nd(x, size=disp.shape[2:], mode='nearest' if '_seg' in k else None)

        # warp source segmentation and image
        if 'seg_metrics' in self.hparams.metric_groups:
            metric_data['warped_src_seg'] = warp(metric_data['src_seg'], disp, interp_mode='nearest')
        
        # Handle group segmentation metrics for groupwise registration
        if 'group_seg_metrics' in self.hparams.metric_groups:
            # For groupwise registration, we need to warp all source segmentations
            # src_seg shape: (num_images, 1, *sizes) for groupwise
            src_seg = metric_data['src_seg']
            # we should permute due to the behavior
            src_seg = src_seg.permute(1,0,2,3)
            src_seg = F.one_hot(src_seg.long(), num_classes=4).squeeze(1).permute(0,3,1,2)
            warped_src_seg = warp(src_seg.float(), disp, interp_mode='bilinear')
            warped_src_seg = warped_src_seg.argmax(dim=1, keepdim=True)


            metric_data['warped_src_seg'] = warped_src_seg.permute(1,0,2,3)
            
        if 'image_metrics' in self.hparams.metric_groups:
            # swap the src_ref of its first two dims if doing groupwise
            if self.hparams.network.type == 'voxelmorph_group' or self.hparams.network.type == 'voxelmorph_group_raw' or self.hparams.network.type == 'parameterized_displacement_field':
                metric_data['src_ref'] = metric_data['src_ref'].permute(1,0,2,3) 
            metric_data['tar_pred'] = warp(metric_data['src_ref'], disp)
        metric_data = {k: x.numpy() for k, x in metric_data.items()}
        return measure_metrics(metric_data, self.hparams.metric_groups, spacing=self.val_dataset.spacing)
    
    def _map(self, data, t, batch_idx, label, p0=None):
        torch.set_grad_enabled(True)
        """
        使用PyTorch进行T1 mapping
        直接在模型内部实现，不依赖外部T1 mapping类
        """
        print('now start to map with PyTorch')
        
        # 获取数据维度
        H, W, L = data.shape
        
        # 将数据转换为PyTorch张量
        x = torch.tensor(t) / 1000  # 转换为秒
        y = torch.tensor(data.reshape(H * W, -1))
        y = y.type(torch.float32)
        x = x.expand(H * W, y.shape[-1])

        if torch.cuda.is_available():
            x = x.cuda()
            y = y.cuda()

        # 初始化参数
        C_init = torch.abs(y.max(axis=1).values.reshape(H * W, 1) / 100)
        k_init = torch.tensor(2) * torch.ones(H * W).reshape(H * W, 1)
        T1_init = torch.ones(H * W).reshape(H * W, 1)

        # 对x按值排序并相应重排y
        x, indices = torch.sort(x)
        y = y[:, indices[0]]

        # 定义损失缓存
        loss_cache = torch.ones(H, W) * 1000

        # 定义参数缓存
        C_cache = C_init.clone().reshape(H, W)
        k_cache = k_init.clone().reshape(H, W)
        T1_cache = T1_init.clone().reshape(H, W)

        if torch.cuda.is_available():
            C_cache = C_cache.cuda()
            k_cache = k_cache.cuda()
            T1_cache = T1_cache.cuda()
            loss_cache = loss_cache.cuda()

        # 对前几个点进行极性翻转，使曲线单调递增
        for k in range(0, 7):  # 极性恢复范围
            print(f'正在进行极性翻转，前{k}个点被翻转')

            # 获取y的硬拷贝
            y_copy = y.clone()
            y_copy[:, :k] = -y_copy[:, :k]

            # 使用MSE损失
            loss_fn_fit = torch.nn.MSELoss(reduction='mean')
            
            # 初始化模型
            model_t1 = self._create_t1_module(H * W, C_init.clone(), k_init.clone(), T1_init.clone())
            # make sure the model is trainable 
            for param in model_t1.parameters():
                param.requires_grad = True

            # 将模型移到GPU（如果可用）
            if torch.cuda.is_available():
                model_t1 = model_t1.cuda()
                x = x.cuda()
                y_copy = y_copy.cuda()
            else:
                model_t1 = model_t1.cpu()
                x = x.cpu()
                y_copy = y_copy.cpu()

            # 使用Adam优化器
            optimizer_t1 = torch.optim.Adam(model_t1.parameters(), lr=3e-4, eps=1e-9)
            scheduler_t1 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_t1, T_max=10000//3, eta_min=1e-5)

            # 对信号强度过低的地方进行掩码
            y_mask = torch.max(y_copy, axis=1).values > 50
            y_copy[~y_mask] = 0

            # 训练循环
            # 初始化移动平均和早停机制
            moving_avg_loss = None
            patience_counter = 0
            patience_threshold = 1e-5
            
            # 使用tqdm创建进度条
            pbar = tqdm(range(10000), desc=f'T1 Mapping {label} (k={k})', leave=False)
            
            for t_step in pbar:
                y_pred = model_t1(x)
                y_pred[~y_mask] = 0
                
                loss_t1 = loss_fn_fit(y_pred / 100, y_copy / 100)
                
                optimizer_t1.zero_grad()
                loss_t1.backward()
                optimizer_t1.step()
                scheduler_t1.step()

                # 更新移动平均损失
                if moving_avg_loss is None:
                    moving_avg_loss = loss_t1.item()
                else:
                    moving_avg_loss = 0.9 * moving_avg_loss + 0.1 * loss_t1.item()
                
                # 更新进度条描述
                pbar.set_postfix({
                    'loss': f'{loss_t1.item():.10f}',
                    'avg_loss': f'{moving_avg_loss:.10f}'
                })
                
                # 每500次迭代评估损失并缓存参数
                if (t_step + 1) % 100 == 0:
                    with torch.no_grad():
                        y_pred = torch.abs(model_t1(x))
                        
                        # 计算MSE损失
                        loss_temp = torch.nn.functional.mse_loss(y_pred, y, reduction='none')
                        loss_temp = loss_temp.mean(axis=1)
                        loss_temp = loss_temp.reshape(H, W)

                        cache_indices = loss_temp < loss_cache
                        loss_cache[cache_indices] = loss_temp[cache_indices]

                        C_cache[cache_indices] = model_t1.C.reshape(H, W)[cache_indices]
                        k_cache[cache_indices] = model_t1.k.reshape(H, W)[cache_indices]
                        T1_cache[cache_indices] = model_t1.T1.reshape(H, W)[cache_indices]

                        # 如果遇到NaN，跳出循环
                        if torch.isnan(loss_t1):
                            print('NaN detected, break the loop')
                            break
                
                # 早停检查：如果移动平均损失变化小于阈值，增加计数器
                if t_step > 100:  # 至少训练100步后再检查早停
                    if abs(moving_avg_loss - loss_t1.item()) < patience_threshold:
                        patience_counter += 1
                        if patience_counter >= 50:  # 连续50次变化很小就停止
                            print(f'Early stopping at step {t_step}, loss change < {patience_threshold}')
                            break
                    else:
                        patience_counter = 0  # 重置计数器
            
            pbar.close()
        
        C_init = C_cache.clone().reshape(H*W,1)
        k_init = k_cache.clone().reshape(H*W,1)
        T1_init = T1_cache.clone().reshape(H*W,1)

        # 计算最终结果
        predicted = T1_cache.cpu().numpy() * 1000 * (k_cache.cpu().numpy() - 1)
        predicted[data.max(axis=2) < 50] = 0
        predicted_C = C_cache.cpu().numpy() * 100
        predicted_k = k_cache.cpu().numpy()
        # save visualization together in matplotlib 
        import matplotlib.pyplot as plt
        plt.figure(figsize=(10, 10))
        plt.imshow(predicted, cmap='jet', vmin=0, vmax=2000)
        plt.colorbar()
        plt.savefig(f'{self.logger.log_dir}/test_results_{batch_idx}_{label}_predicted.png')
        plt.close()
        
        



        # 掩码掉信号强度过低的点
        

        # 计算标准差映射
        T1_module_inference = self._create_t1_module(H * W, C_init, k_init, T1_init)
        y_pred = torch.abs(T1_module_inference(x))
        residual = y_pred - y
        residual_estimation = torch.median(torch.abs(residual)[:, 2:], axis=1).values * 1.48

        # 为每个体素计算SD - 完全向量化版本
        # 替换原来的循环部分 - 简单分批版本
        device = C_init.device
        # 假设 batch_size = 1024 或 2048，根据你的GPU内存调整
        batch_size = 2048
        SD_map = torch.zeros(H * W, dtype=torch.float32, device=device)

        for i in range(0, H * W, batch_size):
            end_idx = min(i + batch_size, H * W)
            batch_C = C_init[i:end_idx]
            batch_k = k_init[i:end_idx]
            batch_T1 = T1_init[i:end_idx]
            batch_x = x[i:end_idx]
            batch_residual = residual_estimation[i:end_idx]

            # 用高效向量化的 _compute_molli_sd_vectorized 处理这一小批
            batch_SD = self._compute_molli_sd_vectorized(batch_C, batch_k, batch_T1, batch_x, batch_residual)
            SD_map[i:end_idx] = batch_SD


        # save nii gz

        predicted_nii = nib.Nifti1Image(predicted, np.eye(4))
        # sdmap reshape 
        SD_map = SD_map.cpu().numpy().reshape(H, W)
        # use the same mask as the predicted
        SD_map[predicted == 0] = 0
        SD_map_nii = nib.Nifti1Image(SD_map, np.eye(4))
        nib.save(predicted_nii, f'{self.logger.log_dir}/test_results_{batch_idx}_{label}_T1_map.nii.gz')
        nib.save(SD_map_nii, f'{self.logger.log_dir}/test_results_{batch_idx}_{label}_SD_map.nii.gz')

        # 准备返回结果
        pmap = np.zeros((H, W, 3))
        for i in range(H):
            for j in range(W):
                if data[i, j, :].max() > 20:
                    pmap[i, j, :] = [predicted_C[i, j], predicted_k[i, j], predicted[i, j]]

        # 保存结果
        re = {}
        re['pmap'] = pmap
        re['sdmap'] = SD_map
        re['null_index'] = np.zeros((H, W))  # 默认值
        re['S'] = residual_estimation.detach().cpu().numpy().reshape(H, W)
        orig_T1err = re['S'][None, None, :, :]
        

        torch.save(re, f'{self.logger.log_dir}/test_results_{batch_idx}_{label}.pt')
        return orig_T1err

    def _create_t1_module(self, batch_size, C_init, k_init, T1_init):
        """
        创建T1信号模型模块
        """
        class T1Module(torch.nn.Module):
            def __init__(self, batch_size, C_init, k_init, T1_init):
                super(T1Module, self).__init__()
                self.batch_size = batch_size
                self.C = torch.nn.Parameter(C_init)# requires_grad=True
                self.k = torch.nn.Parameter(k_init)# requires_grad=True
                self.T1 = torch.nn.Parameter(T1_init)# requires_grad=True
                
            def forward(self, x):
                return self.C * 100 * (1 - self.k * torch.exp(-x / (self.T1)))
        
        return T1Module(batch_size, C_init, k_init, T1_init)

    def _compute_molli_sd_vectorized(self, C, k, T1, tvec, median):
        # 不需要梯度，节省内存
        with torch.no_grad():
            device = C.device
            batch_size = C.shape[0]
            num_timepoints = tvec.shape[1]

            T1_expanded = T1 * 1000 * (k - 1)  # [B, 1]
            c = C * 100  # [B, 1]
            mask = c >= 10

            tvec_expanded = tvec * 1000  # [B, num_timepoints]
            T1_expanded = T1_expanded  # [B, 1]
            c_expanded = c  # [B, 1]
            k_expanded = k  # [B, 1]

            exp_term = torch.exp(-tvec_expanded * (k_expanded - 1) / T1_expanded)  # [B, num_timepoints]
            dc = 1 - k_expanded * exp_term  # [B, num_timepoints]
            dk = -c_expanded * exp_term + c_expanded * k_expanded / T1_expanded * tvec_expanded * exp_term
            dT1 = -c_expanded * k_expanded * exp_term * tvec_expanded * (k_expanded - 1) / T1_expanded / T1_expanded

            # jacobian: [B, 3, num_timepoints]
            jacobian = torch.stack([dT1, dc, dk], dim=1)

            # 逐时间点外积再累加，完全等价于你原来的写法
            D = torch.zeros(batch_size, 3, 3, device=device)
            for t in range(num_timepoints):
                j_t = jacobian[:, :, t].unsqueeze(2)  # [B, 3, 1]
                outer = j_t @ j_t.transpose(1, 2)     # [B, 3, 3]
                D += outer
            D = D / (median.view(-1, 1, 1) ** 2)

            # 正则化防止奇异
            eye = torch.eye(3, device=device).unsqueeze(0).expand(batch_size, -1, -1)
            D_reg = D + 1e-5 * eye

            Dinv = torch.linalg.inv(D_reg)
            SD = torch.sqrt(Dinv[:, 0, 0])
            SD = torch.where(mask.squeeze(-1), SD, torch.zeros_like(SD))
            return SD