import torch
import os
import numpy as np

from pytorch_lightning import LightningModule
# the following is renamed to Logger?
from pytorch_lightning.loggers.logger import merge_dicts
from torch.optim import Adam
from torch.utils.data import DataLoader

from core.transformations import warp
from core.utils import interpolate_nd
from models.utils import get_network, get_loss_fn, get_datasets
from utils.metrics import measure_metrics, pca_metric
from utils.misc import worker_init_fn
from utils.visualise import visualise_result


class LitDLReg(LightningModule):
    """ DL registration base Lightning module"""
    def __init__(self, *args, **kwargs):
        super(LitDLReg, self).__init__()
        self.save_hyperparameters()

        self.train_dataset, self.val_dataset = get_datasets(self.hparams)
        self.network = get_network(self.hparams)
        self.sim_loss_fn, self.reg_loss_fn = get_loss_fn(self.hparams)
        # to adapt pl 2.0
        self.validation_step_metrics= []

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

    def configure_optimizers(self):
        optimizer = Adam(self.parameters(), lr=self.hparams.training.lr)
        if self.hparams.training.lr_decay_step:
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer,
                                                        step_size=self.hparams.training.lr_decay_step,
                                                        gamma=0.1,
                                                        last_epoch=-1)
            return [optimizer], [scheduler]
        else:
            return [optimizer]

    def forward(self, tar, src):
        # pure network forward pass
        # we should add the update of template (tar) here?

        out = self.network(tar, src)
        return out



    def inference(self, batch):
        """ Forward pass and warping source image """
        tar, src = batch['tar'], batch['src']
        
        out = self.forward(tar, src)
        #print(out)
        # out is not a dict but a list
        warped_src = warp(src, out[-1])  # TODO: use warp_fn() with shared grid
        return {'disp': out, 'warped_src': warped_src}

    def loss_fn(self, outputs, batch):
        tar = batch['tar']
        warped_src = outputs['warped_src']

        losses = {}

        # (dis-)similarity loss
        sim_loss = self.sim_loss_fn(tar, warped_src) * self.hparams.loss.sim_loss.weight
        losses['sim_loss'] = sim_loss
        loss = sim_loss

        # regularisation loss
        if self.reg_loss_fn:
            disp = outputs['disp'][-1]
            reg_loss = self.reg_loss_fn(disp) * self.hparams.loss.reg_loss.weight
            losses['reg_loss'] = reg_loss
            loss = loss + reg_loss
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

    def validation_step(self, batch, batch_idx):
        with torch.no_grad():
            for k, x in batch.items():
                # 2D: cardiac-only (1, N_slices, H, W) -> (N_slices, 1, H, W)
                # 3D: (1, 1, D, H, W)
                # excluding the first one which is the name
                if k == 'subj_id': # this will still work fine for OASIS
                    continue
                batch[k] = x.transpose(0, 1)
            val_loss, val_losses, val_outputs = self.forward_and_loss(batch)

        # 将 loss 张量转换为 Python float，避免 merge_dicts/statistics.mean 报错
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
        if (((self.current_epoch+1) % self.hparams.training.log_visual_every_n_epoch == 0)):
            self._log_visual(batch, batch_idx, val_outputs, stage='val')

    # current visualization relies on segmentation mask:
    #  - target segmentation mask type is unknown... needs checking

    def _log_visual(self, batch, batch_idx, outputs, stage='val'):
        vis_data = {k: batch[k].cpu().numpy() for k in ['tar', 'src','src_ref']}
        disp = outputs['disp'][-1].detach().cpu()
        #src_seg = batch['src_seg'].cpu()
        #with torch.no_grad():
            #vis_data['warped_src_seg'] = warp(src_seg, disp, interp_mode='nearest').numpy()
        vis_data['disp'] = disp.numpy()
        vis_data['warped_src'] = outputs['warped_src'].detach().cpu().numpy()
        if stage == 'val':
            torch.save(vis_data, f'{self.logger.log_dir}/{self.global_step}_visual_batch_{batch_idx}.pt')
        fig = visualise_result(vis_data, axis=2)
        self.logger.experiment.add_figure(f'{stage}_visual_{batch_idx}', fig, global_step=self.global_step, close=True)

    def _log_visual_with_seg(self, batch, outputs, stage='val'):
        vis_data = {k: batch[k].cpu().numpy() for k in ['tar', 'src', 'tar_seg', 'src_seg']}
        disp = outputs['disp'][-1].detach().cpu()
        src_seg = batch['src_seg'].cpu()
        with torch.no_grad():
            vis_data['warped_src_seg'] = warp(src_seg, disp, interp_mode='nearest').numpy()
        vis_data['disp'] = disp.numpy()
        vis_data['warped_src'] = outputs['warped_src'].detach().cpu().numpy()

        fig = visualise_result(vis_data, axis=2)
        self.logger.experiment.add_figure(f'{stage}_visual', fig, global_step=self.global_step, close=True)

    def _measure_metrics(self, batch, disp):
        metric_data = {k: x.detach().cpu() for k, x in batch.items() if k != 'subj_id'}
        disp = disp.detach().cpu()
        metric_data['disp'] = disp

        # match size with disp (for multi-resolution)
        for k, x in metric_data.items():
            if x.shape[2:] != disp.shape[2:]:
                metric_data[k] = interpolate_nd(x, size=disp.shape[2:], mode='nearest' if '_seg' in k else None)

        # warp source segmentation and image
        if 'seg_metrics' in self.hparams.metric_groups:
            metric_data['warped_src_seg'] = warp(metric_data['src_seg'], disp, interp_mode='nearest')
        if 'image_metrics' in self.hparams.metric_groups:
            metric_data['tar_pred'] = warp(metric_data['src_ref'], disp)
        metric_data = {k: x.numpy() for k, x in metric_data.items()}
        return measure_metrics(metric_data, self.hparams.metric_groups, spacing=self.val_dataset.spacing)
