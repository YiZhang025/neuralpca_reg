import os
import torch
from core import losses
from core.networks import UNet, GraDIRN, RIM, UNetGroup, T1MappingNet, ParameterizedDisplacementField
from data.datasets import BrainMRInterSubj3D, BrainMRInterSubj2D, CardiacMR2D, CardiacMR2D_MM, Cardiac_MOLLI, Cardiac_ASL, Cardiac_mSASHA, Cardiac_T1rho, CardiacMR2DGroupwise, CardiacMR2DGroupwiseOneShot, B1Mapping2DGroupwiseOneShot, ASL2DGroupwiseOneShot
from data.datasets import Zebrafish2DGroupwiseOneShot
from data.datasets import Perfusion2DGroupwiseOneShot

def get_network(hparams):
    """Configure network"""
    if hparams.network.type == "voxelmorph_group":
        network = UNetGroup(**hparams.network.config)
    elif hparams.network.type == "voxelmorph_group_raw":
        network = UNetGroup(**hparams.network.config)
    elif hparams.network.type == "voxelmorph":
        network = UNet(**hparams.network.config)
    elif hparams.network.type == "gradirn":
        network = GraDIRN(**hparams.network.config)
    elif hparams.network.type == "rim":
        network = RIM(**hparams.network.config)
    elif hparams.network.type == "parameterized_displacement_field":
        network = ParameterizedDisplacementField(**hparams.network.config)
    else:
        raise ValueError(f"Network config ({hparams.network.type}) not recognised.")
    return network

def get_mapping_network(hparams):
    if hparams.mapping_network.type == "t1mapping":
        mapping_network = T1MappingNet(**hparams.mapping_network.config)
        if hparams.mapping_network.load_checkpoint:
            print(f'Loading mapping network from {hparams.mapping_network.load_checkpoint}')
            # remove 'mapping_network.' from state_dict keys
            state_dict = torch.load(hparams.mapping_network.load_checkpoint)['state_dict']
            print('Recreating state_dict for mapping network...')
            new_state_dict = {}
            for k, v in state_dict.items():
                if 'mapping_network.' in k:
                    k = k.replace('mapping_network.', '')
                new_state_dict[k] = v
            mapping_network.load_state_dict(new_state_dict)

        else: 
            print('No mapping network checkpoint provided, training from scratch (not recommended)!!!')
        
    else:
        raise ValueError(f"Network config ({hparams.mapping_network.type}) not recognised.")
    return mapping_network

def get_loss_fn(hparams):
    """ Configure similarity and regularisation loss functions """
    #print(hparams.loss.nmi_config)
    if hparams.loss.sim_loss.type =='nmi':
        sim_loss_fn = losses.MILossGaussian(hparams.loss.nmi_config)
    else:
        sim_loss_fn = {'mse': torch.nn.MSELoss(), 'ncc': losses.NCC().loss}[hparams.loss.sim_loss.type]
    print(hparams.loss.sim_loss.type)
    sim_loss_fn = sim_loss_fn(**hparams.loss.sim_loss.config) if hparams.loss.sim_loss.config else sim_loss_fn
    reg_loss_fn = {'diffusion': losses.diffusion_loss}[hparams.loss.reg_loss.type] if hparams.loss.reg_loss.type else None
    groupwise_loss_fn = {'pca': losses.PCALoss()}[hparams.loss.groupwise_loss.type] if hparams.loss.groupwise_loss.type else None
    cyclic_loss_fn = {'cyclic': losses.cyclic_loss}[hparams.loss.cyclic_loss.type] if hparams.loss.cyclic_loss.type else None
    
    return sim_loss_fn, reg_loss_fn, groupwise_loss_fn, cyclic_loss_fn

def get_map_loss_fn(hparams):
    relax_loss_fn = {'relax': losses.relax_loss}[hparams.loss.relax_loss.type] if hparams.loss.relax_loss else None
    return relax_loss_fn

def get_datasets(hparams):
    assert os.path.exists(hparams.data.train_path), \
        f"Training data path does not exist: {hparams.data.train_path}"
    assert os.path.exists(hparams.data.val_path), \
        f"Validation data path does not exist: {hparams.data.val_path}"

    if hparams.data.name == 'asl_groupwise_with_labels':
        # 注意：此处需要实现ASL2DGroupwiseWithLabels类
        # 暂时使用ASL2DGroupwiseOneShot作为替代
        train_dataset = ASL2DGroupwiseOneShot(
            data_dir=hparams.data.train_path,
            data_idx=getattr(hparams.data, 'data_idx', 0),
            crop_size=hparams.data.crop_size,
            resample_size=hparams.data.resample_size,
            limit_data=hparams.data.train_limit_data,
            batch_size=hparams.data.batch_size
        )
        
        val_dataset = ASL2DGroupwiseOneShot(
            data_dir=hparams.data.val_path,
            data_idx=getattr(hparams.data, 'data_idx', 0),
            crop_size=hparams.data.crop_size,
            resample_size=hparams.data.resample_size,
            limit_data=hparams.data.val_limit_data,
            batch_size=hparams.data.batch_size
        )
    

    elif hparams.data.name == 'brain_camcan':
        train_dataset = BrainMRInterSubj3D(data_dir=hparams.data.train_path,
                                           limit_data=hparams.data.train_limit_data,
                                           crop_size=hparams.data.crop_size,
                                           resample_size=hparams.data.resample_size,
                                           modality=hparams.data.modality,
                                           atlas_path=hparams.data.atlas_path)

        val_dataset = BrainMRInterSubj3D(data_dir=hparams.data.val_path,
                                         crop_size=hparams.data.crop_size,
                                         resample_size=hparams.data.resample_size,
                                         modality=hparams.data.modality,
                                         evaluate=True,
                                         atlas_path=hparams.data.atlas_path)
    if hparams.data.name == 'brain_oasis_2d':
        train_dataset = BrainMRInterSubj2D(data_dir=hparams.data.train_path,
                                           limit_data=hparams.data.train_limit_data,
                                           crop_size=hparams.data.crop_size,
                                           resample_size=hparams.data.resample_size,
                                           modality=hparams.data.modality,
                                           atlas_path=hparams.data.atlas_path)

        val_dataset = BrainMRInterSubj2D(data_dir=hparams.data.val_path,
                                         crop_size=hparams.data.crop_size,
                                         resample_size=hparams.data.resample_size,
                                         modality=hparams.data.modality,
                                         evaluate=True,
                                         atlas_path=hparams.data.atlas_path)

    elif hparams.data.name == 'cardiac_ukbb':
        train_dataset = CardiacMR2D(hparams.data.train_path,
                                    limit_data=hparams.data.train_limit_data,
                                    crop_size=hparams.data.crop_size,
                                    slicing=hparams.data.train_slicing,
                                    batch_size=hparams.data.batch_size
                                    )
        val_dataset = CardiacMR2D(hparams.data.val_path,
                                  crop_size=hparams.data.crop_size,
                                  slicing=hparams.data.val_slicing
                                  )

    elif hparams.data.name == 'cardiac_mm':
        train_dataset = CardiacMR2D_MM(hparams.data.train_path,
                                       crop_size=hparams.data.crop_size,
                                       spacing=hparams.data.spacing,
                                       original_spacing=hparams.data.original_spacing,
                                       slicing=hparams.data.train_slicing,
                                       limit_data=hparams.data.train_limit_data,
                                       batch_size=hparams.data.batch_size
                                       )
        val_dataset = CardiacMR2D_MM(hparams.data.val_path,
                                     crop_size=hparams.data.crop_size,
                                     slicing=hparams.data.val_slicing,
                                     spacing=hparams.data.spacing,
                                     original_spacing=hparams.data.original_spacing
                                     )
        
    elif hparams.data.name == 'cardiac_molli':
        train_dataset = Cardiac_MOLLI(hparams.data.train_path,
                                       crop_size=hparams.data.crop_size,
                                       spacing=hparams.data.spacing,
                                       original_spacing=hparams.data.original_spacing,
                                       slicing=hparams.data.train_slicing,
                                       limit_data=hparams.data.train_limit_data,
                                       batch_size=hparams.data.batch_size
                                       )
        val_dataset = Cardiac_MOLLI(hparams.data.val_path,
                                     crop_size=hparams.data.crop_size,
                                     slicing=hparams.data.val_slicing,
                                     spacing=hparams.data.spacing,
                                     original_spacing=hparams.data.original_spacing
                                     )
    elif hparams.data.name == 'cardiac_msasha':             
        train_dataset = Cardiac_mSASHA(hparams.data.train_path,
                                       crop_size=hparams.data.crop_size,
                                       spacing=hparams.data.spacing,
                                       original_spacing=hparams.data.original_spacing,
                                       slicing=hparams.data.train_slicing,
                                       limit_data=hparams.data.train_limit_data,
                                       batch_size=hparams.data.batch_size
                                       )
        val_dataset = Cardiac_mSASHA(hparams.data.val_path,
                                     crop_size=hparams.data.crop_size,
                                     slicing=hparams.data.val_slicing,
                                     spacing=hparams.data.spacing,
                                     original_spacing=hparams.data.original_spacing
                                     )        
    elif hparams.data.name == 'cardiac_asl':
        train_dataset = Cardiac_ASL(hparams.data.train_path,
                                       crop_size=hparams.data.crop_size,
                                       spacing=hparams.data.spacing,
                                       original_spacing=hparams.data.original_spacing,
                                       slicing=hparams.data.train_slicing,
                                       limit_data=hparams.data.train_limit_data,
                                       batch_size=hparams.data.batch_size,
                                       transform= True
                                       )
        val_dataset = Cardiac_ASL(hparams.data.val_path,
                                     crop_size=hparams.data.crop_size,
                                     slicing=hparams.data.val_slicing,
                                     spacing=hparams.data.spacing,
                                     original_spacing=hparams.data.original_spacing,
                                     transform = False
                                     )
    elif hparams.data.name == 'cardiac_t1rho':
        train_dataset = Cardiac_T1rho(hparams.data.train_path,
                                       crop_size=hparams.data.crop_size,
                                       spacing=hparams.data.spacing,
                                       original_spacing=hparams.data.original_spacing,
                                       slicing=hparams.data.train_slicing,
                                       limit_data=hparams.data.train_limit_data,
                                       batch_size=hparams.data.batch_size,
                                       
                                       )
        val_dataset = Cardiac_T1rho(hparams.data.val_path,
                                     crop_size=hparams.data.crop_size,
                                     slicing=hparams.data.val_slicing,
                                     spacing=hparams.data.spacing,
                                     original_spacing=hparams.data.original_spacing,
                                     transform = False
                                     )
    
    elif hparams.data.name == 'molli_groupwise':
        train_dataset = CardiacMR2DGroupwise(hparams.data.train_path,
                                             crop_size=hparams.data.crop_size,
                                             limit_data=hparams.data.train_limit_data,
                                             batch_size=hparams.data.batch_size,
                                             transform=hparams.data.transform,
                                             load_segmentation=getattr(hparams.data, 'load_segmentation', True),
                                             fitting=getattr(hparams.data, 'fitting', False),
                                             )
        val_dataset = CardiacMR2DGroupwise(hparams.data.val_path,
                                           crop_size=hparams.data.crop_size_after_transform,
                                            transform=False,
                                            load_segmentation=getattr(hparams.data, 'load_segmentation', True),
                                            fitting=getattr(hparams.data, 'fitting', False)
                                           )
        
    elif hparams.data.name == 'molli_groupwise_oneshot':
        train_dataset = CardiacMR2DGroupwiseOneShot(hparams.data.train_path,
                                             crop_size=hparams.data.crop_size,
                                             limit_data=hparams.data.train_limit_data,
                                             batch_size=hparams.data.batch_size,
                                             data_idx = hparams.data.data_index,
                                             load_segmentation=getattr(hparams.data, 'load_segmentation', False),
                                             fitting=getattr(hparams.data, 'fitting', False)
                                             )
        val_dataset = CardiacMR2DGroupwiseOneShot(hparams.data.val_path,
                                           data_idx = hparams.data.data_index,
                                           batch_size=1,
                                           crop_size=hparams.data.crop_size,
                                           load_segmentation=getattr(hparams.data, 'load_segmentation', False),
                                           fitting=getattr(hparams.data, 'fitting', False)
                                           )
    
    elif hparams.data.name == 'molli_groupwise_oneshot_with_labels':
        train_dataset = CardiacMR2DGroupwiseOneshotWithLabels(
                                             data_dir=hparams.data.train_path,
                                             data_idx=hparams.data.data_index,
                                             label_dir=getattr(hparams.data, 'train_label_path', None),
                                             crop_size=hparams.data.crop_size,
                                             limit_data=hparams.data.train_limit_data,
                                             batch_size=hparams.data.batch_size,
                                             load_labels=getattr(hparams.data, 'load_labels', True),
                                             fitting=getattr(hparams.data, 'fitting', True)
                                             )
        val_dataset = CardiacMR2DGroupwiseOneshotWithLabels(
                                           data_dir=hparams.data.val_path,
                                           data_idx=hparams.data.data_index,
                                           label_dir=getattr(hparams.data, 'val_label_path', None),
                                           batch_size=1,
                                           crop_size=hparams.data.crop_size,
                                           load_labels=getattr(hparams.data, 'load_labels', True),
                                           fitting=getattr(hparams.data, 'fitting', True)
                                           )
    
    elif hparams.data.name == 't1rho_groupwise_oneshot':
        train_dataset = CardiacMR2DGroupwiseOneShot(hparams.data.train_path,
                                             crop_size=hparams.data.crop_size,
                                             limit_data=hparams.data.train_limit_data,
                                             batch_size=hparams.data.batch_size,
                                             data_idx = hparams.data.data_index,
                                             fitting=False
                                             )
        val_dataset = CardiacMR2DGroupwiseOneShot(hparams.data.val_path,
                                           data_idx = hparams.data.data_index,
                                           batch_size=1,
                                           crop_size=hparams.data.crop_size,
                                            fitting=False                                          
                                           )

    elif hparams.data.name == 'b1_groupwise_oneshot':
        train_dataset = B1Mapping2DGroupwiseOneShot(hparams.data.train_path,
                                             crop_size=hparams.data.crop_size,
                                             limit_data=hparams.data.train_limit_data,
                                             batch_size=hparams.data.batch_size,
                                             data_idx = hparams.data.data_index
                                             )
        val_dataset = B1Mapping2DGroupwiseOneShot(hparams.data.val_path,
                                             data_idx = hparams.data.data_index,
                                             batch_size=1,
                                             crop_size=hparams.data.crop_size,
                                             )
        
    elif hparams.data.name == 'perfusion_groupwise_oneshot':
        train_dataset = Perfusion2DGroupwiseOneShot(hparams.data.train_path,
                                             crop_size=hparams.data.crop_size,
                                             limit_data=hparams.data.train_limit_data,
                                             batch_size=hparams.data.batch_size,
                                             data_idx = hparams.data.data_index
                                             )
        val_dataset = Perfusion2DGroupwiseOneShot(hparams.data.val_path,
                                           data_idx = hparams.data.data_index,
                                           batch_size=1,
                                           crop_size=hparams.data.crop_size,
                                           )
    elif hparams.data.name =='asl_groupwise_oneshot':
        train_dataset = ASL2DGroupwiseOneShot(hparams.data.train_path,
                                             crop_size=hparams.data.crop_size,
                                             limit_data=hparams.data.train_limit_data,
                                             batch_size=hparams.data.batch_size,
                                             data_idx = hparams.data.data_index
                                             )
        val_dataset = ASL2DGroupwiseOneShot(hparams.data.val_path,
                                             data_idx = hparams.data.data_index,
                                             batch_size=1,
                                             crop_size=hparams.data.crop_size,
                                             )
        
    elif hparams.data.name =='zebrafish_groupwise_oneshot':
        train_dataset = Zebrafish2DGroupwiseOneShot(hparams.data.train_path,
                                             crop_size=hparams.data.crop_size,
                                             limit_data=hparams.data.train_limit_data,
                                             batch_size=hparams.data.batch_size,
                                             data_idx = hparams.data.data_index,
                                             scale=hparams.data.scale
                                             )
        val_dataset = Zebrafish2DGroupwiseOneShot(hparams.data.val_path,
                                             data_idx = hparams.data.data_index,
                                             batch_size=1,
                                             crop_size=hparams.data.crop_size,
                                             scale=hparams.data.scale
                                             )

    else:
        raise ValueError(f'Dataset config ({hparams.data.name}) not recognised.')

    return train_dataset, val_dataset
