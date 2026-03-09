import torch
import os
import glob
import numpy as np
import imageio
import time
from PIL import Image
import scipy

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
from utils.t1map import MOLLIT1mapParallel

class LitDLRegGroup(LightningModule):
    """ DL registration base Lightning module"""
    def __init__(self, *args, **kwargs):
        super(LitDLRegGroup, self).__init__()
        self.save_hyperparameters()

        self.train_dataset, self.val_dataset = get_datasets(self.hparams)
        self.network = get_network(self.hparams)
        self.mapping_network = get_mapping_network(self.hparams)
        # load a pre-trained mapping network in checkpoint if provided and freeze it

       
        # freeze the mapping network, important!
        if True:
            for param in self.mapping_network.parameters():
                param.requires_grad = False
        # Then enable the out layers of the mapping network
        for param in self.mapping_network.out_layers.parameters():
            param.requires_grad = True

            
        

        # get registration loss function
        self.sim_loss_fn, self.reg_loss_fn, self.groupwise_loss_fn, self.cyclic_loss_fn = get_loss_fn(self.hparams)
        # get the relaxation loss function
        self.relax_loss_fn = get_map_loss_fn(self.hparams)
        # to adapt pl 2.0
        self.validation_step_metrics= []
        self.test_step_metrics = []
        self.t1map = MOLLIT1mapParallel()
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
                                                        gamma=0.95,
                                                        last_epoch=-1)
            return [optimizer], [scheduler]
        else:
            return [optimizer]

    def forward(self, src):
        # pure network forward pass
        out = self.network(src)
        return out

    def mapping_network_forward(self, src_ref_rescaled):
        # pure network forward pass
        out = self.mapping_network(src_ref_rescaled)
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
        warped_src_ref = warp(src_ref, out[-1])
        # warped_src [length,1, *size] 
        warped_src = warped_src.permute(1,0,2,3) # [batch, length, *size]
        warped_src_ref = warped_src_ref.permute(1,0,2,3) # [batch, length, *size]

        # (Auxiliary) MAPPING part
        # load the tvec
        tvec = batch['tvec'] * 1e-3 # convert the tvec into seconds
        tvec = tvec.unsqueeze(-1).unsqueeze(-1) # [B,1,*size]
        warped_src_ref_rescaled = warped_src_ref * 1e-2 # compress the value of the image by 100 times
        tvec = tvec.expand(*warped_src_ref_rescaled.shape) # [B, length, *size]
        mapping_net_input = torch.cat([warped_src_ref_rescaled, tvec], dim=1) # [B, length+1, *size]
        
        pmap = self.mapping_network_forward(mapping_net_input) # [B, params_num, *size]
        signal_pred = torch.abs(self.mapping_network.signal_model(tvec, pmap))
        loss_weight = 1. - self.mapping_network.get_air_mask(warped_src_ref_rescaled)
        return {'disp': out, 'warped_src': warped_src, 'warped_src_ref': warped_src_ref,
                'pmap': pmap, 'signal_pred': signal_pred, 'loss_weight': loss_weight}

    def implicit_template(self, batch, outputs):
        """ Calculate implicit template from warped source images """
        warped_src = outputs['warped_src']
        src = batch['src']
        if self.hparams.network.template == 'fixed':
            return src[:,0,:,:].unsqueeze(0)
        elif self.hparams.network.template == 'raw_mean':
            return src.mean(1, keepdim=True)
        elif self.hparams.network.template == 'warped_mean':
            return warped_src.mean(1, keepdim=True)
        elif self.hparams.network.template == 'warped_pca':
            raise NotImplementedError
        
        
        # we first consider the 
        # implicit template is the average of warped source images

    def loss_fn(self, outputs, batch):
        ### Registration part

        warped_src = outputs['warped_src'] #[1, length, *size]
        disp = outputs['disp'][-1]
        template = self.implicit_template(batch, outputs)
        

        losses = {}
        warped_src = warped_src.permute(1,0,2,3) # [length,1, *size]
        template = template.permute(1,0,2,3) # [length,1, *size]
        
        template = template.repeat(warped_src.shape[0],1,1,1) # [length, 1, *size]
        #print(template.shape)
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
        
        ### mapping part
        warped_src_ref = outputs['warped_src_ref'] #[1, length, *size]
        warped_src_ref_rescaled = warped_src_ref * 1e-2 # compress the value of the image by 100 times
        pmap = outputs['pmap'] # [1, params_num, *size]
        loss_weight = outputs['loss_weight'] # [1, 1, *size]
        signal_pred = outputs['signal_pred'] # [1, 1, *size]

        # relaxation loss
        if self.relax_loss_fn:
            relax_loss = self.relax_loss_fn(warped_src_ref_rescaled, signal_pred ,loss_weight) * self.hparams.loss.relax_loss.weight
            losses['relax_loss'] = relax_loss
            loss = loss + relax_loss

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
            if batch_idx == 0 and (self.current_epoch+1) % self.hparams.training.log_visual_every_n_epoch == 0:
                self._log_visual(batch, batch_idx, train_outputs, stage='train')
                self._log_visual_mapping(batch, batch_idx, train_outputs, stage='train')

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

        # 将 loss 张量转换为 Python float，避免 merge_dicts 中 statistics.mean 报错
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

    def _log_validation_visual(self, batch_idx, batch, val_outputs):
        # a minor change on the visualisation number, now we expand it into whole validation set for a while.
        if (((self.current_epoch+1) % self.hparams.training.log_visual_every_n_epoch == 0)) and (batch_idx == 0):
            self._log_visual(batch, batch_idx, val_outputs, stage='val')
            self._log_visual_mapping(batch, batch_idx, val_outputs, stage='val')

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
        # 将 test loss 同样转为 Python float
        test_losses = {k: float(loss.detach().cpu()) for k, loss in test_losses.items()}
        test_metrics = self._measure_metrics(batch, test_outputs['disp'][-1])
        #self._log_test_visual(batch_idx, batch, test_outputs)

        if self.hparams.training.log_pca_metric:
            self._log_validation_ablation(batch_idx, batch, test_outputs)

        # T1 Mapping with SD estimation: we need to load: 1. warped_src_ref, 2. src_ref, 3. tvec
        # batch data should be converted into numpy

        src_ref = batch['src_ref'].squeeze(0).cpu().numpy().transpose(1,2,0) # size, l 
        warped_src_ref = test_outputs['warped_src_ref'].squeeze(0).cpu().numpy().transpose(1,2,0) #  size,l
        raw_pmap = test_outputs['pmap'].squeeze(0).cpu().numpy() # 3, size
        raw_pmap[0] = raw_pmap[0] * 1e2 # recover for curvefit 
        raw_pmap[2] = raw_pmap[2] * 1e3 # recover for curvefit
        if 'molli' in self.hparams.data.name:
            tvec = batch['tvec'].squeeze(0).cpu().numpy()
            #save warped_src_ref, raw_pmap, tvec, and batch_idx into a dict and torch save it for cluster calculation
            torch.save({'warped_src_ref': warped_src_ref, 'raw_pmap': raw_pmap, 'tvec': tvec, 'batch_idx': batch_idx}, f'{self.logger.log_dir}/test_tomap_{batch_idx}.pt')
            #start = time.time()
            #orig_t1_err = self._map(self.t1map, src_ref, tvec, batch_idx, 'orig', raw_pmap)
            #registered_t1_err = self._map(self.t1map, warped_src_ref, tvec, batch_idx, 'registered', raw_pmap)
            #end = time.time()
            #print(f"Time for T1 mapping: {end-start} secs")
            #print(f"Orig T1 error: {np.mean(orig_t1_err)}")
            #print(f"Registered T1 error: {np.mean(registered_t1_err)}")



        total_test_loss_scalar = float(test_loss.detach().cpu())
        step_test_metrics = {'total_loss': total_test_loss_scalar, **test_losses, **test_metrics}
        self.test_step_metrics.append(step_test_metrics)
        #print(val_metrics)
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
        fig = visualise_groupwise_results(vis_data, axis=2)
        self.logger.experiment.add_figure(f'{stage}_visual_{batch_idx}', fig, global_step=self.global_step, close=True)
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
            # src_seg shape: (B, num_images, 1, *sizes) for groupwise
            src_seg = metric_data['src_seg']
            warped_src_seg_group = []
            
            # Warp each segmentation in the group
            for i in range(src_seg.shape[1]):  # iterate over num_images
                src_seg_i = src_seg[:, i:i+1, ...]  # (B, 1, 1, *sizes)
                warped_seg_i = warp(src_seg_i, disp, interp_mode='nearest')
                warped_src_seg_group.append(warped_seg_i)
            
            # Stack all warped segmentations: (B, num_images, 1, *sizes)
            metric_data['warped_src_seg'] = torch.cat(warped_src_seg_group, dim=1)
            
        if 'image_metrics' in self.hparams.metric_groups:
            # swap the src_ref of its first two dims if doing groupwise
            if self.hparams.network.type == 'voxelmorph_group':
                metric_data['src_ref'] = metric_data['src_ref'].permute(1,0,2,3) 
            metric_data['tar_pred'] = warp(metric_data['src_ref'], disp)
        metric_data = {k: x.numpy() for k, x in metric_data.items()}
        return measure_metrics(metric_data, self.hparams.metric_groups, spacing=self.val_dataset.spacing)
    
    def _map(self, t1map, data, t, batch_idx, label, p0=None):
        #filename = f'{self.logger.log_dir}/{self.global_step}'
        inversion_img, pmap, sdmap, null_index, S = t1map.mestimation_abs(1, np.array(t), data, None, p0)
        re = {}
        re['pmap'] = pmap
        re['sdmap'] = sdmap
        re['null_index'] = null_index
        re['S'] = S
        orig_T1err = S[None, None, :, :]

        torch.save(re, f'{self.logger.log_dir}/test_results_{batch_idx}_{label}.pt')
        return orig_T1err