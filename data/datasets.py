import os
import random
import glob
import numpy as np

from torch.utils.data import Dataset
from data.utils import _load2d, _load2d_groupwise, _load3d, _crop_and_pad, _resample, _normalise_intensity, _clean_seg, _load2d_molli
from data.utils import _magic_slicer, _to_tensor, _to_ndarry, _transform
from torchvision.transforms import v2


class _BaseDataset(Dataset):
    def __init__(self, data_dir, limit_data: float = 1., batch_size=1):
        super(_BaseDataset, self).__init__()
        self.data_dir = data_dir
        assert os.path.exists(data_dir), f"Data dir does not exist: {data_dir}"
        self.data_path_dict = dict()
        self.subject_list = self._set_subj_list(limit_data, batch_size)

    def _set_subj_list(self, limit_data, batch_size):
        # this is to sup-sample the dataset for insufficient data scenarios
        assert limit_data <= 1., f'Limit data ratio ({limit_data}) must be <= 1 '
        subj_list = sorted(os.listdir(self.data_dir+'/data'))
        if limit_data < 1.:
            num_subj = len(subj_list)
            subj_list = subj_list[:int(num_subj * limit_data)]  # select the subset
            subj_list *= (int(1 / limit_data) + 1)  # repeat to fill
            subj_list = subj_list[:num_subj]
        return subj_list * batch_size  # normalise by batch size

    def _set_path(self, index):
        """ Set the paths of data files to load and the keys in data_dict"""
        raise NotImplementedError

    def __getitem__(self, index):
        """ Load data and pre-process """
        raise NotImplementedError

    def __len__(self):
        return len(self.subject_list)


    
class CardiacMR2DGroupwise(_BaseDataset):
    def __init__(self,
                 data_dir,
                 crop_size=(160, 160),
                 resample_size=(160, 160),
                 limit_data=1.,
                 batch_size=1,
                 modality='t1t1',
                 transform=False,
                 load_segmentation=True,
                 fitting=True):
        
        super(CardiacMR2DGroupwise, self).__init__(data_dir, limit_data=limit_data, batch_size=batch_size)
        self.crop_size = crop_size
        self.resample_size = resample_size
        self.limit_data = limit_data
        self.load_segmentation = load_segmentation
        self.fitting = fitting
        
        # 更新img_keys基于是否加载分割
        if load_segmentation:
            self.img_keys = ['tar', 'src', 'src_ref', 'src_seg']
        else:
            self.img_keys = ['tar', 'src', 'src_ref']
        
        # 更新fitting_keys基于fitting参数
        if self.fitting:
            self.fitting_keys = ['tvec']
        
        self.spacing = [rsz / csz for rsz, csz in zip(self.resample_size, self.crop_size)]
        self.transform = transform
        
        if transform:
            self.transform_compose = v2.Compose([
                v2.RandomCrop(size=(128, 128)),
                v2.RandomHorizontalFlip(p=0.5),
                v2.RandomVerticalFlip(p=0.5),
                v2.RandomRotation(degrees=45),
            ])

    def _set_path(self, index):
        self.subj_id = self.subject_list[index]
        self.subj_path = f'{self.data_dir}/data/{self.subj_id}'
        
        # 设置tvec路径（基于fitting参数）
        if self.fitting:
            self.subj_tvec_path = f'{self.data_dir}/tvec/{self.subj_id}'
            # 处理.nii.gz到.npy的转换
            if 'nii.gz' in self.subj_tvec_path:
                self.subj_tvec_path = self.subj_tvec_path.replace('.nii.gz', '.npy')
        
        # 设置基本图像路径
        self.data_path_dict['tar'] = self.subj_path
        self.data_path_dict['src'] = self.subj_path
        self.data_path_dict['src_ref'] = self.subj_path
        
        # 设置分割路径（基于load_segmentation参数）
        if self.load_segmentation:
            self.subj_seg_path = f'{self.data_dir}/seg/{self.subj_id}'
            self.data_path_dict['src_seg'] = self.subj_seg_path

    def __getitem__(self, index):
        self._set_path(index)
        
        # 加载tvec数据（基于fitting参数）
        if self.fitting:
            data_tvec = np.load(self.subj_tvec_path)
        
        # 加载图像数据
        data_dict = _load2d_groupwise(self.data_path_dict)
        data_dict = _crop_and_pad(data_dict, self.crop_size)
        data_dict = _normalise_intensity(data_dict, self.img_keys[:2])  # 只对前两个图像进行归一化
        data_dict = _to_tensor(data_dict)
        
        # 应用变换
        if self.transform:
            data_dict = _transform(data_dict, self.img_keys, self.transform_compose)
        
        # 添加tvec数据（基于fitting参数）
        if self.fitting:
            data_dict['tvec'] = data_tvec.astype(np.float32)
        
        data_dict['subj_id'] = self.subj_id
        return data_dict


class _BaseDatasetOneshot(Dataset):
    def __init__(self, data_dir, limit_data: float = 1., batch_size=1, data_idx = None):
        super(_BaseDatasetOneshot, self).__init__()
        self.data_dir = data_dir
        assert os.path.exists(data_dir), f"Data dir does not exist: {data_dir}"
        self.data_path_dict = dict()
        self.data_idx= data_idx
        self.subject_list = self._set_subj_list(limit_data, batch_size, data_idx)

    def _set_subj_list(self, limit_data, batch_size,data_idx):
         # normalise by batch size
        # this is to sup-sample the dataset for insufficient data scenarios
        assert limit_data <= 1., f'Limit data ratio ({limit_data}) must be <= 1 '
        subj_list = sorted(os.listdir(f'{self.data_dir}/data'))
        # Filter files more carefully to support both .npy and .nii.gz files
        filtered_list = []
        for file in subj_list:
            if file.endswith('.npy') or file.endswith('.nii.gz'):
                filtered_list.append(file)
        subj_list = filtered_list
        
        subj_list = [subj_list[data_idx]]
        #print(subj_list)
        if limit_data < 1.:
            num_subj = len(subj_list)
            subj_list = subj_list[:int(num_subj * limit_data)]  # select the subset
            subj_list *= (int(1 / limit_data) + 1)  # repeat to fill
            subj_list = subj_list[:num_subj]
        return subj_list * batch_size  # normalise by batch size

    def _set_path(self, index):
        """ Set the paths of data files to load and the keys in data_dict"""
        raise NotImplementedError

    def __getitem__(self, index):
        """ Load data and pre-process """
        raise NotImplementedError

    def __len__(self):
        return len(self.subject_list)

class CardiacMR2DGroupwiseOneShot(_BaseDatasetOneshot):
    def __init__(self,
                 data_dir,
                 data_idx, # this will make sure the index can match
                 crop_size=(160, 160),
                 resample_size=(160, 160),
                 limit_data=1.,
                 batch_size=1,
                 fitting = False,
                 modality='t1t1',
                 load_segmentation=True):
        # we need to think about more: 1. choice of template (atlus)
        # the difference is that now we consider each dataset is just
        # of length one
        
        super(CardiacMR2DGroupwiseOneShot, self).__init__(data_dir, limit_data=limit_data, batch_size=batch_size, data_idx = data_idx)
        self.crop_size = crop_size
        self.resample_size = resample_size
        self.limit_data = limit_data
        self.load_segmentation = load_segmentation
        # Update img_keys based on whether segmentation is loaded
        if load_segmentation:
            self.img_keys = ['tar', 'src','src_ref','src_seg']
        else:
            self.img_keys = ['tar', 'src','src_ref']
        self.fitting = fitting
        if self.fitting:
            self.fitting_keys = ['tvec']
        self.spacing = [rsz / csz for rsz, csz, in zip(self.resample_size, self.crop_size)]

        print("Currently Working on the "+ str(self.subject_list) + " dataset")

    def _set_path(self, index):
        self.subj_id = self.subject_list[index]
        self.subj_path = f'{self.data_dir}/data/{self.subj_id}'
        if self.fitting:
            self.subj_tvec_path = f'{self.data_dir}/tvec/{self.subj_id}'
            # Handle .nii.gz to .npy conversion for tvec path
            if 'nii.gz' in self.subj_tvec_path:
                self.subj_tvec_path = self.subj_tvec_path.replace('.nii.gz', '.npy')
        
        self.data_path_dict['tar'] = self.subj_path
        self.data_path_dict['src'] = self.subj_path
        self.data_path_dict['src_ref'] = self.subj_path
        # src_ref uses the same path by default in anonymized package.
        self.data_path_dict['src_ref'] = self.subj_path
        
        # Add segmentation path if needed
        if self.load_segmentation:
            self.subj_seg_path = f'{self.data_dir}/seg/{self.subj_id}'
            self.data_path_dict['src_seg'] = self.subj_seg_path     

    def __getitem__(self, index):
        self._set_path(index)
        if self.fitting:
            data_tvec = np.load(self.subj_tvec_path)
        data_dict = _load2d_groupwise(self.data_path_dict)
        data_dict = _crop_and_pad(data_dict, self.crop_size)
        data_dict = _normalise_intensity(data_dict, self.img_keys[:2]) # the normalization is based on channel so will be fine for groupwise
        data_dict = _to_tensor(data_dict)
        # print the size of image 
        #print(data_dict['src'].shape)
        if self.fitting:
            data_dict['tvec'] = data_tvec.astype(np.float32)  
        data_dict['subj_id'] = self.subj_id
        return data_dict



class ASL2DGroupwiseOneShot(_BaseDatasetOneshot):
    def __init__(self,
                 data_dir,
                 data_idx, # this will make sure the index can match
                 crop_size=(128, 128),
                 resample_size=(128, 128),
                 limit_data=1.,
                 batch_size=1,
                 
                 modality='t1t1'):
        # we need to think about more: 1. choice of template (atlus)
        # the difference is that now we consider each dataset is just
        # of length one
        
        super(ASL2DGroupwiseOneShot, self).__init__(data_dir, limit_data=limit_data, batch_size=batch_size, data_idx = data_idx)
        self.crop_size = crop_size
        self.resample_size = resample_size
        self.limit_data = limit_data
        self.img_keys = ['tar', 'src','src_ref',
                         'img','phs','real','imag']
        
        self.spacing = [rsz / csz for rsz, csz, in zip(self.resample_size, self.crop_size)]

        print("Currently Working on the "+ str(self.subject_list) + " dataset")
    def _set_subj_list(self, limit_data, batch_size,data_idx):
         # normalise by batch size
        # this is to sup-sample the dataset for insufficient data scenarios
        assert limit_data <= 1., f'Limit data ratio ({limit_data}) must be <= 1 '
        subj_list = sorted(os.listdir(f'{self.data_dir}/img'))
        for file in subj_list:
            if not file.endswith('.npy'):
                subj_list.remove(file)
        
        subj_list = [subj_list[data_idx]]
        #print(subj_list)
        if limit_data < 1.:
            num_subj = len(subj_list)
            subj_list = subj_list[:int(num_subj * limit_data)]  # select the subset
            subj_list *= (int(1 / limit_data) + 1)  # repeat to fill
            subj_list = subj_list[:num_subj]
        return subj_list * batch_size  # normalise by batch size
    def _set_path(self, index):
        self.subj_id = self.subject_list[index]
        self.subj_path = f'{self.data_dir}/img/{self.subj_id}'
        self.data_path_dict['tar'] = self.subj_path
        self.data_path_dict['src'] = self.subj_path
        self.data_path_dict['src_ref'] = self.subj_path     

        self.data_path_dict['img'] = self.subj_path
        self.data_path_dict['phs'] = f'{self.data_dir}/phs/{self.subj_id}'
        self.data_path_dict['real'] = f'{self.data_dir}/real/{self.subj_id}'
        self.data_path_dict['imag'] = f'{self.data_dir}/imag/{self.subj_id}'

    def __getitem__(self, index):
        self._set_path(index)
        data_dict = _load2d_groupwise(self.data_path_dict)
        data_dict = _crop_and_pad(data_dict, self.crop_size)
        data_dict = _normalise_intensity(data_dict, self.img_keys[:2],clip_range_percentile=(3,97)) # the normalization is based on channel so will be fine for groupwise
        data_dict = _to_tensor(data_dict) 
        data_dict['subj_id'] = self.subj_id
        return data_dict

class B1Mapping2DGroupwiseOneShot(_BaseDatasetOneshot):
    def __init__(self,
                 data_dir,
                 data_idx, # this will make sure the index can match
                 crop_size=(128, 128),
                 resample_size=(128, 128),
                 limit_data=1.,
                 batch_size=1,
                 
                 modality='t1t1'):
        # we need to think about more: 1. choice of template (atlus)
        # the difference is that now we consider each dataset is just
        # of length one
        
        super(B1Mapping2DGroupwiseOneShot, self).__init__(data_dir, limit_data=limit_data, batch_size=batch_size, data_idx = data_idx)
        self.crop_size = crop_size
        self.resample_size = resample_size
        self.limit_data = limit_data
        self.img_keys = ['tar', 'src','src_ref',
                         'magIms','phaseIms','realIms','imagIms']
        
        self.spacing = [rsz / csz for rsz, csz, in zip(self.resample_size, self.crop_size)]

        print("Currently Working on the "+ str(self.subject_list) + " dataset")
    def _set_subj_list(self, limit_data, batch_size,data_idx):
         # normalise by batch size
        # this is to sup-sample the dataset for insufficient data scenarios
        assert limit_data <= 1., f'Limit data ratio ({limit_data}) must be <= 1 '
        subj_list = sorted(os.listdir(f'{self.data_dir}/magIms'))
        for file in subj_list:
            if not file.endswith('.npy'):
                subj_list.remove(file)
        
        subj_list = [subj_list[data_idx]]
        print(subj_list)
        if limit_data < 1.:
            num_subj = len(subj_list)
            subj_list = subj_list[:int(num_subj * limit_data)]  # select the subset
            subj_list *= (int(1 / limit_data) + 1)  # repeat to fill
            subj_list = subj_list[:num_subj]
        return subj_list * batch_size  # normalise by batch size
    def _set_path(self, index):
        self.subj_id = self.subject_list[index]
        self.subj_path = f'{self.data_dir}/magIms/{self.subj_id}'
        self.data_path_dict['tar'] = self.subj_path
        self.data_path_dict['src'] = self.subj_path
        self.data_path_dict['src_ref'] = self.subj_path     

        self.data_path_dict['magIms'] = self.subj_path
        self.data_path_dict['phaseIms'] = f'{self.data_dir}/phaseIms/{self.subj_id}'
        self.data_path_dict['realIms'] = f'{self.data_dir}/realIms/{self.subj_id}'
        self.data_path_dict['imagIms'] = f'{self.data_dir}/imagIms/{self.subj_id}'

    def __getitem__(self, index):
        self._set_path(index)
        data_dict = _load2d_groupwise(self.data_path_dict)
        data_dict = _crop_and_pad(data_dict, self.crop_size)
        data_dict = _normalise_intensity(data_dict, self.img_keys[:2],clip_range_percentile=(3,98)) # the normalization is based on channel so will be fine for groupwise
        data_dict = _to_tensor(data_dict) 
        data_dict['subj_id'] = self.subj_id
        return data_dict

class Perfusion2DGroupwiseOneShot(_BaseDatasetOneshot):
    def __init__(self,
                 data_dir,
                 data_idx, # this will make sure the index can match
                 crop_size=(208, 208),
                 resample_size=(208, 208),
                 limit_data=1.,
                 batch_size=1,
                 
                 modality='t1t1'):
        # we need to think about more: 1. choice of template (atlus)
        # the difference is that now we consider each dataset is just
        # of length one
        
        super(Perfusion2DGroupwiseOneShot, self).__init__(data_dir, limit_data=limit_data, batch_size=batch_size, data_idx = data_idx)
        self.crop_size = crop_size
        self.resample_size = resample_size
        self.limit_data = limit_data
        self.img_keys = ['tar', 'src','src_ref']
        
        self.spacing = [rsz / csz for rsz, csz, in zip(self.resample_size, self.crop_size)]

        print("Currently Working on the "+ str(self.subject_list) + " dataset")
    def _set_subj_list(self, limit_data, batch_size,data_idx):
         # normalise by batch size
        # this is to sup-sample the dataset for insufficient data scenarios
        assert limit_data <= 1., f'Limit data ratio ({limit_data}) must be <= 1 '
        subj_list = sorted(os.listdir(f'{self.data_dir}'))
        for file in subj_list:
            if not file.endswith('.npy'):
                subj_list.remove(file)
        
        subj_list = [subj_list[data_idx]]
        print(subj_list)
        if limit_data < 1.:
            num_subj = len(subj_list)
            subj_list = subj_list[:int(num_subj * limit_data)]  # select the subset
            subj_list *= (int(1 / limit_data) + 1)  # repeat to fill
            subj_list = subj_list[:num_subj]
        return subj_list * batch_size  # normalise by batch size
    def _set_path(self, index):
        self.subj_id = self.subject_list[index]
        self.subj_path = f'{self.data_dir}/{self.subj_id}'
        self.data_path_dict['tar'] = self.subj_path
        # if spsg is in in the subject id, we replace the 'spsg' with 'SIIM' when read the src
        if 'spsg' in self.subj_id:
            self.data_path_dict['src'] = self.subj_path.replace('spsg','SIIM')
            
        elif 'SIIM' in self.subj_id:
            self.data_path_dict['src'] = self.subj_path.replace('SIIM','SIIM')
            
        else:
            self.data_path_dict['src'] = self.subj_path
        #print(self.data_path_dict['src'])
        self.data_path_dict['src_ref'] = self.subj_path     


    def __getitem__(self, index):
        self._set_path(index)
        data_dict = _load2d_groupwise(self.data_path_dict)
        data_dict = _crop_and_pad(data_dict, self.crop_size)
        data_dict = _normalise_intensity(data_dict, self.img_keys[:2], clip_range_percentile=(0,98)) # the normalization is based on channel so will be fine for groupwise
        data_dict = _to_tensor(data_dict) 
        data_dict['subj_id'] = self.subj_id
        return data_dict

class Zebrafish2DGroupwiseOneShot(_BaseDatasetOneshot):
    def __init__(self,
                 data_dir,
                 data_idx, # this will make sure the index can match
                 crop_size=(1024, 1024),
                 resample_size=(1024, 1024),
                 limit_data=1.,
                 batch_size=1,
                 scale = 0.25,
                 
                 modality='t1t1'):
        # we need to think about more: 1. choice of template (atlus)
        # the difference is that now we consider each dataset is just
        # of length one
        
        super(Zebrafish2DGroupwiseOneShot, self).__init__(data_dir, limit_data=limit_data, batch_size=batch_size, data_idx = data_idx)
        self.crop_size = crop_size
        self.resample_size = resample_size
        self.limit_data = limit_data
        self.img_keys = ['tar', 'src','src_ref'
                         ]
        
        self.spacing = [rsz / csz for rsz, csz, in zip(self.resample_size, self.crop_size)]
        self.scale = scale
        print("Currently Working on the "+ str(self.subject_list) + " dataset")
    def _set_subj_list(self, limit_data, batch_size,data_idx):
         # normalise by batch size
        # this is to sup-sample the dataset for insufficient data scenarios
        assert limit_data <= 1., f'Limit data ratio ({limit_data}) must be <= 1 '
        subj_list = sorted(os.listdir(f'{self.data_dir}'))
        for file in subj_list:
            if not file.endswith('.npy'):
                subj_list.remove(file)
        
        subj_list = [subj_list[data_idx]]
        print(subj_list)
        if limit_data < 1.:
            num_subj = len(subj_list)
            subj_list = subj_list[:int(num_subj * limit_data)]  # select the subset
            subj_list *= (int(1 / limit_data) + 1)  # repeat to fill
            subj_list = subj_list[:num_subj]
        return subj_list * batch_size  # normalise by batch size
    def _set_path(self, index):
        self.subj_id = self.subject_list[index]
        self.subj_path = f'{self.data_dir}/{self.subj_id}'
        self.data_path_dict['tar'] = self.subj_path
        self.data_path_dict['src'] = self.subj_path
        self.data_path_dict['src_ref'] = self.subj_path     
    def __getitem__(self, index):
        self._set_path(index)
        data_dict = _load2d_groupwise(self.data_path_dict)
        data_dict = _crop_and_pad(data_dict, self.crop_size)
        data_dict = _normalise_intensity(data_dict, self.img_keys[:2],clip_range_percentile=(94.5, 99.5)) # the normalization is based on channel so will be fine for groupwise
        

        if False:
            # make all non zero to 1
            data_dict['src'] = (data_dict['src'] > 0).astype(np.float32)
            data_dict['tar'] = (data_dict['tar'] > 0).astype(np.float32)
        
        data_dict = _to_tensor(data_dict) 
        data_dict['subj_id'] = self.subj_id
        if self.scale != 1:
            data_dict = _resample(data_dict, scale_factor = self.scale)

        return data_dict
class BrainMRInterSubj3D(_BaseDataset):
    def __init__(self,
                 data_dir,
                 crop_size=(160, 192, 196),
                 resample_size=(160, 192, 196),
                 limit_data=1.,
                 batch_size=1,
                 modality='t1t1',
                 evaluate=True,
                 atlas_path=None):
        super(BrainMRInterSubj3D, self).__init__(data_dir, limit_data=limit_data, batch_size=batch_size)
        self.crop_size = crop_size
        self.resample_size = resample_size
        self.img_keys = ['tar', 'src']
        self.evaluate = evaluate
        self.modality = modality
        self.atlas_path = atlas_path
        # Note: original data spacings are 1mm in all dimensions
        self.spacing = [rsz / csz for rsz, csz, in zip(self.resample_size, self.crop_size)]

    def _set_path(self, index):
        # choose the target and source subjects/paths
        if self.atlas_path is None:
            self.tar_subj_id = self.subject_list[index]
            self.tar_subj_path = f'{self.data_dir}/{self.tar_subj_id}'
        else:
            self.tar_subj_path = self.atlas_path

        if self.evaluate:
            # so in the test set, all subjects are registered to the next subject.
            self.src_subj_id = self.subject_list[(index+1) % len(self.subject_list)]

        else:
            # in the training set, the subjects are registered to a random subject in the dataset
            self.src_subj_id = random.choice(self.subject_list)
        self.src_subj_path = f'{self.data_dir}/{self.src_subj_id}'

        # target and source paths
        # in OASIS, always use aligned_norm
        self.data_path_dict['tar'] = f'{self.tar_subj_path}/aligned_norm.nii.gz'
        if self.modality == 't1t1':
            self.data_path_dict['src'] = f'{self.src_subj_path}/aligned_norm.nii.gz'
        elif self.modality == 't1t2':
            self.data_path_dict['src'] = f'{self.src_subj_path}/T2_brain.nii.gz'
        else:
            raise ValueError(f'Modality ({self.modality}) not recognised.')

        if self.evaluate:
            self.img_keys.append('src_ref')
            self.data_path_dict['src_ref'] = f'{self.src_subj_path}/aligned_norm.nii.gz'
            # let's first try using 35 segment information for dice evaluation
            self.data_path_dict['tar_seg'] = f'{self.tar_subj_path}/aligned_seg35.nii.gz'
            self.data_path_dict['src_seg'] = f'{self.src_subj_path}/aligned_seg35.nii.gz'

    def __getitem__(self, index):
        self._set_path(index)
        data_dict = _load3d(self.data_path_dict)
        data_dict = _crop_and_pad(data_dict, self.crop_size)
        data_dict = _normalise_intensity(data_dict, self.img_keys)
        data_dict = _to_tensor(data_dict)
        if self.crop_size != self.resample_size:
            data_dict = _resample(data_dict, size=tuple(self.resample_size))
        return data_dict

# TODO: add the option of 2D Brain Intersubject dataset...


class BrainMRInterSubj2D(_BaseDataset):
    def __init__(self,
                 data_dir,
                 crop_size=(160, 192),
                 resample_size=(160, 192),
                 limit_data=1.,
                 batch_size=1,
                 modality='t1t1',
                 evaluate=True,
                 atlas_path=None,
                 num_labels = 24):
        super(BrainMRInterSubj2D, self).__init__(data_dir, limit_data=limit_data, batch_size=batch_size)
        self.crop_size = crop_size
        self.resample_size = resample_size
        self.img_keys = ['tar', 'src']
        self.evaluate = evaluate
        self.modality = modality
        self.atlas_path = atlas_path
        # Note: original data spacings are 1mm in all dimensions
        self.spacing = [rsz / csz for rsz, csz, in zip(self.resample_size, self.crop_size)]
        self.num_labels = num_labels

    def _set_path(self, index):
        # choose the target and source subjects/paths
        if self.atlas_path is None:
            self.tar_subj_id = self.subject_list[index]
            self.tar_subj_path = f'{self.data_dir}/{self.tar_subj_id}'
        else:
            self.tar_subj_path = self.atlas_path

        if self.evaluate:
            # so in the test set, all subjects are registered to the next subject.
            self.src_subj_id = self.subject_list[(index+1) % len(self.subject_list)]

        else:
            self.src_subj_id = random.choice(self.subject_list)
        self.src_subj_path = f'{self.data_dir}/{self.src_subj_id}'

        # target and source paths
        # in OASIS, always use slice_norm
        self.data_path_dict['tar'] = f'{self.tar_subj_path}/slice_norm.nii.gz'
        if self.modality == 't1t1':
            self.data_path_dict['src'] = f'{self.src_subj_path}/slice_norm.nii.gz'
        elif self.modality == 't1t2':
            self.data_path_dict['src'] = f'{self.src_subj_path}/T2_brain.nii.gz'
        else:
            raise ValueError(f'Modality ({self.modality}) not recognised.')

        if self.evaluate:
            self.img_keys.append('src_ref')
            self.data_path_dict['src_ref'] = f'{self.src_subj_path}/slice_norm.nii.gz'
            # let's first try using 24 segment information for dice evaluationc qwgrt 
            if self.num_labels == 24:
                self.data_path_dict['tar_seg'] = f'{self.tar_subj_path}/slice_seg24.nii.gz'
                self.data_path_dict['src_seg'] = f'{self.src_subj_path}/slice_seg24.nii.gz'
            elif self.num_labels == 4:
                self.data_path_dict['tar_seg'] = f'{self.tar_subj_path}/slice_seg4.nii.gz'
                self.data_path_dict['src_seg'] = f'{self.src_subj_path}/slice_seg4.nii.gz'
            else:
                raise ValueError(f'Number of labels ({self.num_labels}) not recognised.')

    def __getitem__(self, index):
        self._set_path(index)
        data_dict = _load2d(self.data_path_dict)
        data_dict = _crop_and_pad(data_dict, self.crop_size)
        data_dict = _normalise_intensity(data_dict, self.img_keys, clip_range_percentile=(1, 99))
        data_dict = _to_tensor(data_dict)
        if self.crop_size != self.resample_size:
            data_dict = _resample(data_dict, size=tuple(self.resample_size))
        return data_dict


class CardiacMR2D(_BaseDataset):
    def __init__(self,
                 data_dir,
                 limit_data=1.,
                 batch_size=1,
                 slice_range=None,
                 slicing=None,
                 crop_size=(160, 160),
                 spacing=(1.8, 1.8),
                 original_spacing=(1.8, 1.8)
                 ):
        super(CardiacMR2D, self).__init__(data_dir, limit_data=limit_data, batch_size=batch_size)
        self.crop_size = crop_size
        self.img_keys = ['tar', 'src', 'src_ref']
        self.slice_range = slice_range
        self.slicing = slicing
        self.spacing = spacing
        self.original_spacing = original_spacing

    def _set_path(self, index):
        self.subj_id = self.subject_list[index]
        self.subj_path = f'{self.data_dir}/{self.subj_id}'
        self.data_path_dict['tar'] = f'{self.subj_path}/sa_ED.nii.gz'
        self.data_path_dict['src'] = f'{self.subj_path}/sa_ES.nii.gz'
        self.data_path_dict['src_ref'] = self.data_path_dict['src']
        self.data_path_dict['tar_seg'] = f'{self.subj_path}/label_sa_ED.nii.gz'
        self.data_path_dict['src_seg'] = f'{self.subj_path}/label_sa_ES.nii.gz'

    def __getitem__(self, index):
        self._set_path(index)
        data_dict = _load2d(self.data_path_dict)
        data_dict = _magic_slicer(data_dict, slice_range=self.slice_range, slicing=self.slicing)
        if self.original_spacing != self.spacing:
            # resample if spacing changes
            data_dict = _to_tensor(data_dict)
            scale_factor = tuple([os / s for (os, s) in zip(self.original_spacing, self.spacing)])
            data_dict = _resample(data_dict, scale_factor=scale_factor)
            data_dict = _to_ndarry(data_dict)
        data_dict = _crop_and_pad(data_dict, self.crop_size)
        data_dict = _normalise_intensity(data_dict, self.img_keys)
        data_dict = _to_tensor(data_dict)
        # the subj_id can be returned for fast ablation evaluation?
        data_dict['subj_id'] = self.subj_id
        return data_dict


class CardiacMR2D_MM(CardiacMR2D):
    def __init__(self, *args, **kwargs):
        super(CardiacMR2D_MM, self).__init__(*args, **kwargs)

    def _set_path(self, index):
        self.subj_id = self.subject_list[index]
        self.subj_path = f'{self.data_dir}/{self.subj_id}'
        self.data_path_dict['tar'] = f'{self.subj_path}/ED_img.nii.gz'
        self.data_path_dict['src'] = f'{self.subj_path}/ES_img.nii.gz'
        self.data_path_dict['src_ref'] = self.data_path_dict['src']
        self.data_path_dict['tar_seg'] = f'{self.subj_path}/ED_seg.nii.gz'
        self.data_path_dict['src_seg'] = f'{self.subj_path}/ES_seg.nii.gz'

    def __getitem__(self, index):
        data_dict = super(CardiacMR2D_MM, self).__getitem__(index)
        if self.slicing != 'random':
            data_dict = _to_tensor(_clean_seg(_to_ndarry(data_dict)))
        return data_dict

class _BaseDataset_MOLLI(Dataset):
    def __init__(self, data_dir, limit_data: float = 1., batch_size=1):
        super(_BaseDataset_MOLLI, self).__init__()
        self.data_dir = data_dir
        assert os.path.exists(data_dir), f"Data dir does not exist: {data_dir}"
        self.data_path_dict = dict()
        self.subject_list = self._set_subj_list(limit_data, batch_size)


    # why there's a need to multiply by batch size?
    def _set_subj_list(self, limit_data, batch_size):
        # this is to sup-sample the dataset for insufficient data scenarios
        assert limit_data <= 1., f'Limit data ratio ({limit_data}) must be <= 1 '
        subj_list = sorted(os.listdir(self.data_dir+'/moving'))
        subj_list = [subj_list[i].split('_moving')[0] for i in range(len(subj_list))]
        #subj_list = sorted(os.listdir(self.data_dir))
        if limit_data < 1.:
            num_subj = len(subj_list)
            subj_list = subj_list[:int(num_subj * limit_data)]  # select the subset
            subj_list *= (int(1 / limit_data) + 1)  # repeat to fill
            subj_list = subj_list[:num_subj]
        return subj_list * batch_size  # normalise by batch size

    def _set_path(self, index):
        """ Set the paths of data files to load and the keys in data_dict"""
        raise NotImplementedError

    def __getitem__(self, index):
        """ Load data and pre-process """
        raise NotImplementedError

    def __len__(self):
        return len(self.subject_list)

class Cardiac_MOLLI(_BaseDataset_MOLLI):
    def __init__(self,
                 data_dir,
                 limit_data=1.,
                 batch_size=1,
                 slice_range=None,
                 slicing=None,
                 crop_size=(128, 128),
                 spacing=(1.8, 1.8),
                 original_spacing=(1.8, 1.8),
                 custom_data_dir = True,
                 clip_percentile = (1,95)
                 ):
        super(Cardiac_MOLLI, self).__init__(data_dir, limit_data=limit_data, batch_size=batch_size)
        self.crop_size = crop_size 
        self.img_keys = ['tar', 'src', 'src_ref'] # keys for the data_dict to be parsed to the model
        self.slice_range = slice_range
        self.slicing = slicing
        self.spacing = spacing
        self.original_spacing = original_spacing
        self.clip_percentile = clip_percentile

    def _set_path(self, index):
        self.subj_id = self.subject_list[index]
        self.subj_path = f'{self.data_dir}/{self.subj_id}'
        self.data_path_dict['tar'] = glob.glob(self.data_dir+'/fixed/'+self.subj_id+'*')[0]
        self.data_path_dict['src'] = glob.glob(self.data_dir+'/moving/'+self.subj_id+'*')[0]
        self.data_path_dict['src_ref'] = glob.glob(self.data_dir+'/moving/'+self.subj_id+'*')[0]
        #self.data_path_dict['tar_seg'] = f'{self.subj_path}/label_sa_ED.nii.gz'
        #self.data_path_dict['src_seg'] = f'{self.subj_path}/label_sa_ES.nii.gz'

    def __getitem__(self, index):
        self._set_path(index)
        data_dict = _load2d_molli(self.data_path_dict)
        data_dict = _magic_slicer(data_dict, slice_range=self.slice_range, slicing=self.slicing)
        if self.original_spacing != self.spacing:
            # resample if spacing changes
            data_dict = _to_tensor(data_dict)
            scale_factor = tuple([os / s for (os, s) in zip(self.original_spacing, self.spacing)])
            data_dict = _resample(data_dict, scale_factor=scale_factor)
            data_dict = _to_ndarry(data_dict)
        data_dict = _crop_and_pad(data_dict, self.crop_size)
        # only fixed and moving are normalized, leaving the rest untouched for potential future use on quantitative mapping
        data_dict = _normalise_intensity(data_dict, self.img_keys[:2], clip_range_percentile=self.clip_percentile)
        data_dict = _to_tensor(data_dict)
        # maybe add the subj_id for fast ablation evaluation?
        data_dict['subj_id'] = self.subj_id
        return data_dict

class Cardiac_mSASHA(_BaseDataset_MOLLI):
    def __init__(self,
                 data_dir,
                 limit_data=1.,
                 batch_size=1,
                 slice_range=None,
                 slicing=None,
                 crop_size=(128, 128),
                 spacing=(1.8, 1.8),
                 original_spacing=(1.8, 1.8),
                 custom_data_dir = True,
                 clip_percentile = (1,95)
                 ):
        super(Cardiac_mSASHA, self).__init__(data_dir, limit_data=limit_data, batch_size=batch_size)
        self.crop_size = crop_size
        self.img_keys = ['tar', 'src', 'src_ref']
        self.slice_range = slice_range
        self.slicing = slicing
        self.spacing = spacing
        self.original_spacing = original_spacing
        self.clip_percentile = clip_percentile

    def _set_path(self, index):
        self.subj_id = self.subject_list[index]
        self.subj_path = f'{self.data_dir}/{self.subj_id}'
        self.data_path_dict['tar'] = glob.glob(self.data_dir+'/fixed/'+self.subj_id+'*')[0]
        self.data_path_dict['src'] = glob.glob(self.data_dir+'/moving/'+self.subj_id+'*')[0]
        self.data_path_dict['src_ref'] = glob.glob(self.data_dir+'/moving/'+self.subj_id+'*')[0]
        #self.data_path_dict['tar_seg'] = f'{self.subj_path}/label_sa_ED.nii.gz'
        #self.data_path_dict['src_seg'] = f'{self.subj_path}/label_sa_ES.nii.gz'

    def __getitem__(self, index):
        self._set_path(index)
        data_dict = _load2d_molli(self.data_path_dict)
        data_dict = _magic_slicer(data_dict, slice_range=self.slice_range, slicing=self.slicing)
        if self.original_spacing != self.spacing:
            # resample if spacing changes
            data_dict = _to_tensor(data_dict)
            scale_factor = tuple([os / s for (os, s) in zip(self.original_spacing, self.spacing)])
            data_dict = _resample(data_dict, scale_factor=scale_factor)
            data_dict = _to_ndarry(data_dict)
        data_dict = _crop_and_pad(data_dict, self.crop_size)
        # only fixed and moving are normalized, leaving the rest untouched for potential future use on quantitative mapping
        data_dict = _normalise_intensity(data_dict, self.img_keys[:2], clip_range_percentile=self.clip_percentile)
        data_dict = _to_tensor(data_dict)
        # maybe add the subj_id for fast ablation evaluation?
        data_dict['subj_id'] = self.subj_id
        return data_dict

# the following are reserved for collaborative work with other groups!
class Cardiac_ASL(_BaseDataset_MOLLI):
    def __init__(self,
                 data_dir,
                 limit_data=1.,
                 batch_size=1,
                 slice_range=None,
                 slicing=None,
                 crop_size=(128, 128),
                 spacing=(1.8, 1.8),
                 original_spacing=(1.8, 1.8),
                 custom_data_dir = True,
                 transform = False
                 ):
        super(Cardiac_ASL, self).__init__(data_dir, limit_data=limit_data, batch_size=batch_size)
        self.crop_size = crop_size
        # src_ref is the reference image to be used for final evaluation
        self.img_keys = ['tar', 'src', 'src_ref','phs','real','imag']
        self.slice_range = slice_range
        self.slicing = slicing
        self.spacing = spacing
        self.original_spacing = original_spacing
        self.transform = transform
        '''
        if self.transform:
            self.transform_compose = A.Compose([
                A.ElasticTransform(p=0.5, alpha=1, sigma=5, alpha_affine=5),
                A.RandomBrightnessContrast(p=0.5, contrast_limit= (-0.5, 1.5), brightness_limit=(-0.5, 1.5),brightness_by_max=False),
                A.RandomGamma(p=0.5, gamma_limit=(50, 150), eps=None),  
                ])
        '''
    def _set_path(self, index):
        self.subj_id = self.subject_list[index]
        self.subj_path = f'{self.data_dir}/{self.subj_id}'
        self.data_path_dict['tar'] = glob.glob(self.data_dir+'/fixed/'+self.subj_id+'*')[0]
        self.data_path_dict['src'] = glob.glob(self.data_dir+'/moving/'+self.subj_id+'*')[0]
        self.data_path_dict['src_ref'] = glob.glob(self.data_dir+'/moving/'+self.subj_id+'*')[0]
        self.data_path_dict['phs'] = glob.glob(self.data_dir+'/phaseIms/'+self.subj_id+'*')[0]
        self.data_path_dict['real'] = glob.glob(self.data_dir+'/realIms/'+self.subj_id+'*')[0]
        self.data_path_dict['imag'] = glob.glob(self.data_dir+'/imagIms/'+self.subj_id+'*')[0]

        #self.data_path_dict['tar_seg'] = f'{self.subj_path}/label_sa_ED.nii.gz'
        #self.data_path_dict['src_seg'] = f'{self.subj_path}/label_sa_ES.nii.gz'

    def __getitem__(self, index):
        self._set_path(index)
        data_dict = _load2d_molli(self.data_path_dict)
        data_dict = _magic_slicer(data_dict, slice_range=self.slice_range, slicing=self.slicing)
        if self.original_spacing != self.spacing:
            # resample if spacing changes
            data_dict = _to_tensor(data_dict)
            scale_factor = tuple([os / s for (os, s) in zip(self.original_spacing, self.spacing)])
            data_dict = _resample(data_dict, scale_factor=scale_factor)
            data_dict = _to_ndarry(data_dict)
        data_dict = _crop_and_pad(data_dict, self.crop_size)
        # as we don't want to ruin the original data, only first two copies of moving and fixed images are considered
        data_dict = _normalise_intensity(data_dict, self.img_keys[:2])
        #if self.transform:
            #data_dict = _transform(data_dict, self.img_keys[1], self.transform_compose)
        data_dict = _to_tensor(data_dict)
        #print(data_dict.keys())
        return data_dict

class Cardiac_T1rho(_BaseDataset_MOLLI):
    def __init__(self,
                 data_dir,
                 limit_data=1.,
                 batch_size=1,
                 slice_range=None,
                 slicing=None,
                 crop_size=(160, 160),
                 spacing=(1.8, 1.8),
                 original_spacing=(1.8, 1.8),
                 custom_data_dir = True,
                 transform = False
                 ):
        super(Cardiac_T1rho, self).__init__(data_dir, limit_data=limit_data, batch_size=batch_size)
        self.crop_size = crop_size
        # src_ref is the reference image to be used for final evaluation
        self.img_keys = ['tar', 'src', 'src_ref']
        self.slice_range = slice_range
        self.slicing = slicing
        self.spacing = spacing
        self.original_spacing = original_spacing
        self.transform = transform
        '''
        if self.transform:
            self.transform_compose = A.Compose([
                A.ElasticTransform(p=0.5, alpha=1, sigma=5, alpha_affine=5),
                A.RandomBrightnessContrast(p=0.5, contrast_limit= (-0.5, 1.5), brightness_limit=(-0.5, 1.5),brightness_by_max=False),
                A.RandomGamma(p=0.5, gamma_limit=(50, 150), eps=None),  
                ])
        '''
    def _set_path(self, index):
        self.subj_id = self.subject_list[index]
        self.subj_path = f'{self.data_dir}/{self.subj_id}'
        self.data_path_dict['tar'] = glob.glob(self.data_dir+'/fixed/'+self.subj_id+'*')[0]
        self.data_path_dict['src'] = glob.glob(self.data_dir+'/moving/'+self.subj_id+'*')[0]
        self.data_path_dict['src_ref'] = glob.glob(self.data_dir+'/moving/'+self.subj_id+'*')[0]

    def __getitem__(self, index):
        self._set_path(index)
        data_dict = _load2d_molli(self.data_path_dict)
        data_dict = _magic_slicer(data_dict, slice_range=self.slice_range, slicing=self.slicing)
        if self.original_spacing != self.spacing:
            # resample if spacing changes
            data_dict = _to_tensor(data_dict)
            scale_factor = tuple([os / s for (os, s) in zip(self.original_spacing, self.spacing)])
            data_dict = _resample(data_dict, scale_factor=scale_factor)
            data_dict = _to_ndarry(data_dict)
        data_dict = _crop_and_pad(data_dict, self.crop_size)
        # as we don't want to ruin the original data, only first two copies of moving and fixed images are considered
        data_dict = _normalise_intensity(data_dict, self.img_keys[:2])
        #if self.transform:
            #data_dict = _transform(data_dict, self.img_keys[1], self.transform_compose)
        data_dict = _to_tensor(data_dict)
        #print(data_dict.keys())
        return data_dict
