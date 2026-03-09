import os
import subprocess
from glob import glob

import numpy as np
import torch    
from utils.image_io import save_nifti, load_nifti
import itk
import time

class Identity(object):
    def __init__(self):
        pass

    def __call__(self, tar, src):
        # identity disp (N, 2, H, W) or (1, 3, H, W, D)
        img_size = tar.size()
        ndim = tar.ndim - 2
        disp = torch.zeros((img_size[0], ndim, *img_size[2:]))
        output = {'disp': [disp]}
        return output

class Elastix(object):
    """ Elastix registration by calling itk python wrapper"""
    # the wrapper should take numpy array as input and output
    def __init__(self,
                 rigid=False
                 ):
        self.rigid = rigid
    # we assume the input should be the torch tensor
    def __call__(self, tar, src):
        # convert torch tensor to numpy array
        tar = tar.cpu().detach().numpy().astype(np.float32)[0,0]
        src = src.cpu().detach().numpy().astype(np.float32)[0,0]
        print(tar.shape)
        # call elastix registration
        # convert the output to torch tensor
        tar_itk = itk.image_from_array(tar)
        src_itk = itk.image_from_array(src)

        parameter_object = itk.ParameterObject.New()
        parameter_map_bspline = parameter_object.GetDefaultParameterMap('bspline', 3, 4) # with a spacing of 4
        parameter_map_bspline["FinalBSplineInterpolationOrder"] = ["3"]
        parameter_map_bspline["Metric1Weight"] = ["1.25"]
        parameter_object.AddParameterMap(parameter_map_bspline)
        start_time = time.time()
        print(parameter_object)
        result_image, result_transform_parameters = itk.elastix_registration_method(
            tar_itk,
            src_itk,
            parameter_object=parameter_object,
            log_to_console=False
        )
        
        end_time = time.time()
        print(f"Elapsed time: {end_time - start_time}")
        # set start time for registration
        disp = itk.transformix_deformation_field(
            src_itk, result_transform_parameters)

        # tensorize the output
        disp = torch.tensor(itk.array_from_image(disp))[None]
        output = {'disp': [disp]}
        output['warped_src'] = [torch.tensor(itk.array_from_image(result_image)).unsqueeze(0)[None]]
        return output
    

class MIRTK(object):
    """ MIRTK registration by calling $mirtk applications"""
    def __init__(self,
                 mirtk_path=None,
                 ds=6,
                 model='SVFFD',
                 sim='NMI',
                 bins=64,
                 be=1e-4,
                 work_dir=None,
                 debug=False
                 ):
        self.model = model
        self.sim = sim
        self.ds = ds
        self.be = be
        self.bins = bins

        self.mirtk_path = mirtk_path
        assert mirtk_path is not None, 'MIRTK path not specified'
        self.debug = debug

        # configure working directory for MIRTK
        if work_dir is None:
            self.work_dir = os.getcwd() + '/workdir'
        else:
            self.work_dir = work_dir

    def _register(self, tar_path, src_path, dof_path, ndim):
        # Register
        cmd_register = f'{self.mirtk_path} register {tar_path} {src_path} ' \
                       f'-sim {self.sim} ' \
                       f'-model {self.model} ' \
                       f'-ds {self.ds} ' \
                       f'-be {self.be} ' \
                       f'-bins {self.bins} ' \
                       f'-window 7 ' \
                       f'-dofout {dof_path} ' \
                       f'-levels 3 ' \
                       f'-padding -1 '
        subprocess.check_call(cmd_register, shell=True)

        # Convert dof to disp
        disp_pred_path = self.work_dir + f'/disp_pred.nii.gz'
        cmd_dof_disp = f'{self.mirtk_path} convert-dof {dof_path} {disp_pred_path} ' \
                       f'-output-format disp_voxel ' \
                       f'-target {tar_path}'
        subprocess.check_call(cmd_dof_disp, shell=True)

        # Load converted disp
        if ndim == 2:
            disp = load_nifti(disp_pred_path)[..., 0, 0, :2]  # (H, W, 2)
            disp = np.moveaxis(disp, -1, 0)  # (2, H, W)
        elif ndim == 3:
            disp = load_nifti(disp_pred_path)[..., 0, :]  # (H, W, D, 3)
            disp = np.moveaxis(disp, -1, 0)[np.newaxis, ...]  # (1, 3, H, W, D)
        return disp

    def register2d(self, tar, src):
        """ 2D registration via splitting the volume to 2D slices,
         input Tensors shape (N, 1, H, W)"""

        # save the target and source image to work_dir
        tar_path = self.work_dir + "/tar.nii.gz"
        src_path = self.work_dir + "/src.nii.gz"
        # (N, 1, H, W) -> (H, W, N)
        tar = tar.cpu().numpy()[:, 0, ...].transpose(1, 2, 0)
        src = src.cpu().numpy()[:, 0, ...].transpose(1, 2, 0)
        save_nifti(tar, tar_path)
        save_nifti(src, src_path)

        # split volume into 2D slices
        split_volume_idmat(tar_path, f'{self.work_dir}/tar_z')
        split_volume_idmat(src_path, f'{self.work_dir}/src_z')

        disp_stack = []
        for z in range(len(glob(f'{self.work_dir}/tar_z*'))):
            tar_path_z = f'{self.work_dir}/tar_z{z:02d}.nii.gz'
            src_path_z = f'{self.work_dir}/src_z{z:02d}.nii.gz'
            dof_path_z = f'{self.work_dir}/dof_z{z:02d}.dof.gz'
            disp_z = self._register(tar_path_z, src_path_z, dof_path_z, ndim=2)
            disp_stack += [disp_z]
        return np.array(disp_stack)

    def register3d(self, tar, src):
        """Execute MIRTK registration of a volume pair,
         input/return Tensors shape (N, 3, H, W, D)"""
        # save the target and source image to work_dir
        tar_path = self.work_dir + "/tar.nii.gz"
        save_nifti(tar.cpu().numpy()[0, 0, ...], tar_path)
        src_path = self.work_dir + "/src.nii.gz"
        save_nifti(src.cpu().numpy()[0, 0, ...], src_path)

        # call MIRTK registration
        dof_path = self.work_dir + "/dof_out.dof.gz"
        disp = self._register(tar_path, src_path, dof_path, ndim=3)
        return disp

    def __call__(self, tar, src):
        ndim = tar.ndim - 2

        # set up work_dir
        if not os.path.exists(self.work_dir):
            os.makedirs(self.work_dir)

        # perform registration
        if ndim == 2:
            disp = self.register2d(tar, src)
        elif ndim == 3:
            disp = self.register3d(tar, src)
        else:
            raise RuntimeError(f'Unknown dimension {ndim}')

        # clean up work_dir
        if not self.debug:
            os.system(f'rm -r {self.work_dir}')
        return torch.from_numpy(disp).type_as(tar)


# Groupwise baseline classes
class IdentityGroupwise(object):
    def __init__(self):
        pass

    def __call__(self, imgs):
        # imgs: torch.Tensor, shape [B, N, H, W] or [N, H, W]
        # identity disp for groupwise
        img_size = imgs.size()
        if len(img_size) == 4:  # [B, N, H, W]
            ndim = 2
            disp = torch.zeros((img_size[0], img_size[1], ndim, *img_size[2:]))
        else:  # [N, H, W]
            ndim = 2
            disp = torch.zeros((img_size[0], ndim, *img_size[1:]))
        output = {'disp': [disp]}
        return output

class ElastixGroupwise(object):
    """ Elastix groupwise registration by calling itk python wrapper"""
    
    def __init__(self, rigid=False):
        self.rigid = rigid
    
    def __call__(self, imgs):
        # imgs: torch.Tensor, shape [B, N, H, W] or [N, H, W]
        # convert torch tensor to numpy array
        if len(imgs.shape) == 4:  # [B, N, H, W]
            imgs = imgs.cpu().detach().numpy().astype(np.float32)[0]  # [N, H, W]
        else:  # [N, H, W]
            imgs = imgs.cpu().detach().numpy().astype(np.float32)
        
        print(f"Groupwise registration for {imgs.shape[0]} images")
        
        # call elastix groupwise registration
        # convert the output to torch tensor
        imgs_itk = itk.image_from_array(imgs)
        
        # Create Groupwise Parameter Object
        parameter_object = itk.ParameterObject.New()
        groupwise_parameter_map = parameter_object.GetDefaultParameterMap('groupwise',1)
        groupwise_parameter_map["Metric"] = ["PCAMetric2"]
        groupwise_parameter_map['FinalBSplineInterpolationOrder'] = ['0']
        
        # 可以调整参数
        # print the parameter map
        print(groupwise_parameter_map)
        
        parameter_object.AddParameterMap(groupwise_parameter_map)
        
        start_time = time.time()
        print(parameter_object)
        
        # Call registration function
        # both fixed and moving image should be set with the vector_itk to prevent elastix from throwing errors
        result_image, result_transform_parameters = itk.elastix_registration_method(
            imgs_itk, imgs_itk,
            parameter_object=parameter_object,
            log_to_console=True
        )
        
        end_time = time.time()
        print(f"Groupwise registration elapsed time: {end_time - start_time}")
        
        # Get displacement fields for each image
        # For groupwise registration, we need to get displacement field for each image
     
        
       
        # Get displacement field for each image
        disp = itk.transformix_deformation_field(
        imgs_itk, result_transform_parameters)
        


        # tensorize the output
        disp = torch.tensor(itk.array_from_image(disp))
        output = {'disp': [disp]}
        output['warped_src'] = [torch.tensor(itk.array_from_image(result_image)).unsqueeze(0)[None]]
        return output
