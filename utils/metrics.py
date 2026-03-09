from functools import partial
import numpy as np
import pandas as pd
import scipy.ndimage
import SimpleITK as sitk
import torch
import os
from torchvision.transforms.functional import center_crop

from utils.image import bbox_from_mask, bbox_crop
from utils.misc import save_dict_to_csv


def measure_metrics(metric_data, metric_groups, spacing=(1., 1.), dice_volume_2d=True):
    """
    Wrapper function for calculating all metrics
    Args:
        metric_data: (dict) data used for calculation of metrics
        metric_groups: (list of strings) name of metric groups
        spacing: (tuple of floats) physical spacing on each voxel dimension (in mm)
        dice_volume_2d: (bool) if True, measures Dice for 2D cardiac images by volume

    Returns:
        metrics_results: (dict) {metric_name: metric_value}
    """
    # using groups to share some pre-processings
    # keys must match metric_groups and params.metric_groups
    metric_fn_groups = {'disp_metrics': measure_disp_metrics,
                        'image_metrics': measure_image_metrics,
                        'seg_metrics': partial(measure_seg_metrics, spacing=spacing, volume_2d=dice_volume_2d),
                        'group_seg_metrics': partial(measure_group_seg_metrics, spacing=spacing, volume_2d=dice_volume_2d)}

    metric_results = dict()
    for group in metric_groups:
        metric_results.update(metric_fn_groups[group](metric_data))
    return metric_results


def measure_disp_metrics(metric_data):
    """
    Metrics on displacements.
    If roi_mask is given, the disp is masked and only evaluate in the bounding box of the mask.
    """
    disp = metric_data['disp']
    if 'disp_gt' in metric_data.keys():
        disp_gt = metric_data['disp_gt']

    if 'roi_mask' in metric_data.keys():
        # mask the disp if ROI mask is given
        roi_mask = metric_data['roi_mask']  # (N, 1, *(sizes))
        mask_bbox, mask_bbox_mask = bbox_from_mask(roi_mask[:, 0, ...])
        disp = disp * roi_mask
        disp = bbox_crop(disp, mask_bbox)
        if 'disp_gt' in metric_data.keys():
            disp_gt = disp_gt * roi_mask
            disp_gt = bbox_crop(disp_gt, mask_bbox)

    disp_metric_results = dict()

    # Jacobian metrics
    disp_metric_results.update(calculate_jacobian_metrics(disp))

    # direct disp accuracies if ground truth disp is given
    if 'disp_gt' in metric_data.keys():
        disp_metric_results.update({'aee': np.sqrt(((disp - disp_gt) ** 2).sum(axis=1)).mean(),
                                    'rmse_disp': np.sqrt(((disp - disp_gt) ** 2).sum(axis=1).mean())})

    return disp_metric_results


def measure_image_metrics(metric_data):
    """ Metrics comparing images """
    img = metric_data['tar']
    img_pred = metric_data['tar_pred']  # (N, 1, *sizes)

    # crop out image by the roi mask bounding box if given
    if 'roi_mask' in metric_data.keys():
        roi_mask = metric_data['roi_mask']
        mask_bbox, mask_bbox_mask = bbox_from_mask(roi_mask[:, 0, ...])
        img = bbox_crop(img, mask_bbox)
        img_pred = bbox_crop(img_pred, mask_bbox)
    return {'rmse_image': np.sqrt(((img - img_pred) ** 2).mean())}


def measure_seg_metrics(metric_data, spacing=(1., 1., 1.), volume_2d=True):
    """ Metrics comparing segmentations, if `volume_2d=True` Dice is measured by volume for 2D """
    seg_gt = metric_data['tar_seg']
    seg_pred = metric_data['warped_src_seg']

    if seg_gt.ndim == 4 and volume_2d:
        seg_gt_dice = seg_gt.transpose(1, 0, 2, 3)[np.newaxis, ...]
        seg_pred_dice = seg_pred.transpose(1, 0, 2, 3)[np.newaxis, ...]
        dice = multiclass_score(seg_pred_dice, seg_gt_dice, one_class_dice, score_name='dice')
    else:
        dice = multiclass_score(seg_pred, seg_gt, one_class_dice, score_name='dice')

    # meansure surface distance on slices for 2D, volumes for 3D
    #asd = multiclass_score(seg_pred, seg_gt, one_class_average_surface_distance, score_name='asd', spacing=spacing)
    hd = multiclass_score(seg_pred, seg_gt, one_class_hausdorff_distance, score_name='hd', spacing=spacing)
    return {**dice,
            # **asd,
             **hd}


def measure_group_seg_metrics(metric_data, spacing=(1., 1., 1.), volume_2d=True):
    """ 
    Group segmentation metrics that calculate pairwise overlap between all segmentations in the group.
    This is particularly useful for groupwise registration where we want to measure the consistency
    between all warped segmentations.
    
    Args:
        metric_data: dict containing warped segmentations
        spacing: physical spacing for distance calculations
        volume_2d: if True, measures Dice by volume for 2D images
    
    Returns:
        dict: group dice scores for each class and overall average
    """
    # For groupwise registration, we expect warped_src_seg to contain multiple segmentations
    # shape should be (N, num_images,  *sizes) where N is batch size, num_images is number of images in group
    seg_group = metric_data['warped_src_seg']  # (N, num_images *sizes)
    
    # 获取所有类别（排除背景0）
    label_classes = np.unique(seg_group)[1:]  # excluding backgrounds
    
    results = {}
    
    for label_class in label_classes:
        # 为当前类别创建二值掩码 (N, num_images, *sizes)
        binary_masks = (seg_group == label_class).astype(np.float32)
        
        # 计算当前类别的pairwise dice scores
        dice_score = calculate_pairwise_dice(binary_masks)
        results[f'group_dice_class_{label_class}'] = dice_score
        
        # 计算当前类别的group IOU
        iou_score = calculate_group_iou(binary_masks)
        results[f'group_iou_class_{label_class}'] = iou_score
    
    # 计算所有类别的平均值
    dice_scores = [v for k, v in results.items() if 'dice' in k]
    iou_scores = [v for k, v in results.items() if 'iou' in k]
    
    results['group_dice_avg'] = np.nanmean(dice_scores)
    results['group_iou_avg'] = np.nanmean(iou_scores)
    
    return results


def calculate_pairwise_dice(binary_masks):
    """
    高效计算所有pair的Dice score平均值
    
    Args:
        binary_masks: (N, num_images, *sizes) 二值掩码
    
    Returns:
        float: 所有pair的Dice score平均值
    """
    N, num_images = binary_masks.shape[:2]
    
    if num_images < 2:
        return 0.0
    
    # 计算所有图像的前景像素数 (N, num_images)
    foreground_counts = binary_masks.sum(axis=tuple(range(2, binary_masks.ndim)))
    
    # 计算所有pair的intersection
    total_dice = 0.0
    pair_count = 0
    
    for i in range(num_images):
        for j in range(i + 1, num_images):
            # 计算intersection (N, *sizes)
            intersection = binary_masks[:, i] * binary_masks[:, j]
            intersection_sum = intersection.sum(axis=tuple(range(1, intersection.ndim)))
            
            # Dice = 2 * intersection / (sum1 + sum2)
            dice = 2 * intersection_sum / (foreground_counts[:, i] + foreground_counts[:, j] + 1e-7)
            total_dice += dice.mean()
            pair_count += 1
    
    return total_dice / pair_count if pair_count > 0 else 0.0


def calculate_group_iou(binary_masks):
    """
    高效计算group IOU (所有分割的交集/并集)
    
    Args:
        binary_masks: (N, num_images, *sizes) 二值掩码
    
    Returns:
        float: IOU score
    """
    N = binary_masks.shape[0]
    
    # 计算所有分割的交集 (N, *sizes)
    intersection = np.ones_like(binary_masks[:, 0])
    for i in range(binary_masks.shape[1]):
        intersection = intersection * binary_masks[:, i]
    
    # 计算所有分割的并集 (N, *sizes)
    union = np.zeros_like(binary_masks[:, 0])
    for i in range(binary_masks.shape[1]):
        union = np.maximum(union, binary_masks[:, i])
    
    # 计算IOU
    intersection_sum = intersection.sum(axis=tuple(range(1, intersection.ndim)))
    union_sum = union.sum(axis=tuple(range(1, union.ndim)))
    
    iou = intersection_sum / (union_sum + 1e-7)
    return iou.mean()


def multiclass_score_group(y_group, score_fn, score_name=None, **kwargs):
    """
    Compute a metric score from a group of label maps over classes.
    This function calculates pairwise metrics between all combinations in the group.
    
    Args:
        y_group: (numpy.ndarray, shape (N, 1, num_images, *sizes)) group of predicted label masks
        score_fn: function handle that computes the metric for one class across the group
        score_name: name of the score prefixing to the output dict
        kwargs: keyword arguments for score_fn
    
    Returns:
        score: (dict) {f'{score_name}_class_{label_classes}': class_score, ...}
    """
    # Get unique labels excluding background (0)
    label_classes = np.unique(y_group)[1:]  # excluding background
    
    scores = {}
    for label_class in label_classes:
        # Create binary masks for this class across all images in the group
        y_group_class = np.equal(y_group, label_class).astype(np.float32).squeeze(axis=1)  # (N, num_images, *sizes)
        scores[f'{score_name}_class_{label_class}'] = score_fn(y_group_class, **kwargs)
    
    # Calculate average across all classes
    scores[f'{score_name}_avg'] = np.nanmean([score for score in scores.values()])
    return scores


def one_class_group_dice(y_group):
    """
    Calculate average pairwise Dice score between all segmentations in a group for one class.
    
    Args:
        y_group: (numpy.ndarray, shape (N, num_images, *sizes)) binary label masks for one class
                 where N is batch size, num_images is number of images in the group
    
    Returns:
        float: average pairwise Dice score across all combinations
    """
    batch_size, num_images = y_group.shape[:2]
    all_dice_scores = []
    
    for n in range(batch_size):
        group_n = y_group[n]  # (num_images, *sizes)
        pairwise_dice = []
        
        # Calculate Dice for all pairwise combinations
        for i in range(num_images):
            for j in range(i + 1, num_images):  # j > i to avoid duplicates and self-comparison
                seg_i = group_n[i]  # (*sizes)
                seg_j = group_n[j]  # (*sizes)
                
                # Calculate Dice between seg_i and seg_j
                true_positive = seg_i * seg_j
                true_positive = true_positive.sum()
                seg_i_positive = seg_i.sum()
                seg_j_positive = seg_j.sum()
                
                dice_score = 2 * true_positive / (seg_i_positive + seg_j_positive + 1e-7)
                pairwise_dice.append(dice_score)
        
        # Average Dice for this batch item
        if pairwise_dice:  # Check if we have any valid comparisons
            all_dice_scores.append(np.mean(pairwise_dice))
    
    # Return average across all batches
    return np.mean(all_dice_scores) if all_dice_scores else 0.0


def calculate_jacobian_metrics(disp):
    """
    Calculate Jacobian related regularity metrics.

    Args:
        disp: (numpy.ndarray, shape (N, ndim, *sizes) Displacement field

    Returns:
        folding_ratio: (scalar) Folding ratio (ratio of Jacobian determinant < 0 points)
        mag_grad_jac_det: (scalar) Mean magnitude of the spatial gradient of Jacobian determinant
    """
    negative_det_J = []
    mag_grad_det_J = []
    std_log_det_J = []
    for n in range(disp.shape[0]):
        disp_n = np.moveaxis(disp[n, ...], 0, -1)  # (*sizes, ndim)
        jac_det_n = jacobian_det(disp_n)
        negative_det_J += [(jac_det_n < 0).sum() / np.prod(jac_det_n.shape)]
        mag_grad_det_J += [np.abs(np.gradient(jac_det_n)).mean()]
        std_log_det_J += [np.log(jac_det_n.clip(1e-9, 1e9)).std()]
    return {'negative_det_J': np.mean(negative_det_J),
            'mag_grad_det_J': np.mean(mag_grad_det_J),
            'std_log_det_J': np.mean(std_log_det_J)}


def jacobian_det(disp):
    """
    Calculate Jacobian determinant of displacement field of one image/volume (2D/3D)

    Args:
        disp: (numpy.ndarray, shape (*sizes, ndim)) Displacement field

    Returns:
        jac_det: (numpy.ndarray, shape (*sizes) Point-wise Jacobian determinant
    """
    disp_img = sitk.GetImageFromArray(disp.astype('float32'), isVector=True)
    jac_det_img = sitk.DisplacementFieldJacobianDeterminant(disp_img)
    jac_det = sitk.GetArrayFromImage(jac_det_img)
    return jac_det


def multiclass_score(y_pred, y, score_fn, score_name=None, **kwargs):
    """
    Compute a metric score from label maps over classes

    Args:
        y_pred: (numpy.ndarray, shape (N, 1, *sizes)) predicted label mask
        y: (numpy.ndarray, shape (N, 1, *sizes)) ground truth label mask
        score_fn: function handle of the function that compute the metric for one class
        score_name: name of the score prefixing to the output dict
        kwargs: keyword arguments for score_fn

    Returns:
        score: (dict) {f'{score_name}_class_{label_classes}': class_score, ...}
    """
    label_classes = np.unique(y_pred)[1:]  # excluding background

    scores = {}
    for label_class in label_classes:
        y_pred_class = np.equal(y_pred, label_class).astype(np.float32).squeeze(axis=1)
        y_class = np.equal(y, label_class).astype(np.float32).squeeze(axis=1)
        scores[f'{score_name}_class_{label_class}'] = score_fn(y_pred_class, y_class, **kwargs)
    scores[f'{score_name}_avg'] = np.nanmean([score for score in scores.values()])
    return scores


def one_class_dice(y_pred, y):
    """
    Dice score between two label masks (not one-hot) for one class

    Args:
        y_pred: (numpy.ndarray, shape (N, *sizes)) binary predicted label mask
        y: (numpy.ndarray, shape (N, *sizes)) binary ground truth label mask

    Returns:
        float: Dice score
    """
    true_positive = y_pred * y
    true_positive = true_positive.sum(axis=tuple(range(1, true_positive.ndim)))
    y_pred_positive = y_pred.sum(axis=tuple(range(1, y_pred.ndim)))
    y_positive = y.sum(axis=tuple(range(1, y.ndim)))
    return np.mean(2 * true_positive / (y_pred_positive + y_positive + 1e-7))


def one_class_hausdorff_distance(y_pred, y, spacing=(1., 1.)):
    """
    Hausdorff distance between two label masks (not one-hot) for one class

    Args:
        y_pred: (numpy.ndarray, shape (N, *sizes)) binary predicted label mask
        y: (numpy.ndarray, shape (N, *sizes)) binary ground truth label mask
        spacing (list, float): pixel/voxel spacings

    Returns:
        hausdorff_distance (float)
    """
    hausdorff_distance_filter = sitk.HausdorffDistanceImageFilter()
    batch_size = y_pred.shape[0]
    result = []

    for i in range(batch_size):
        y_pred_img = sitk.GetImageFromArray(y_pred[i].astype('float32'))
        y_pred_img.SetSpacing(spacing)
        y_img = sitk.GetImageFromArray(y[i].astype('float32'))
        y_img.SetSpacing(spacing)
        try:
            hausdorff_distance_filter.Execute(y_pred_img, y_img)
            hd = hausdorff_distance_filter.GetHausdorffDistance()
            result.append(hd)
        except:
            # skip empty masks
            if y_pred[i].sum() == 0 or y[i].sum() == 0:
                continue
    return np.mean(result)


def one_class_average_surface_distance(y_pred, y, spacing=(1., 1.,)):
    """
    Average surface distance between two label masks (not one-hot) for one class

    Args:
        y_pred: (numpy.ndarray, shape (N, *sizes)) binary predicted label mask
        y: (numpy.ndarray, shape (N, *sizes)) binary ground truth label mask
        spacing (list, float): pixel/voxel spacings

    Returns:
        average surface distance (float)
    """
    hausdorff_distance_filter = sitk.HausdorffDistanceImageFilter()
    batch_size = y_pred.shape[0]
    result = []

    for i in range(batch_size):
        y_pred_img = sitk.GetImageFromArray(y_pred[i].astype('float32'))
        y_pred_img.SetSpacing(spacing)
        y_img = sitk.GetImageFromArray(y[i].astype('float32'))
        y_img.SetSpacing(spacing)
        try:
            hausdorff_distance_filter.Execute(y_pred_img, y_img)
            hd = hausdorff_distance_filter.GetAverageHausdorffDistance()
        except:
            # skip empty masks
            if y_pred[i].sum() == 0 or y[i].sum() == 0:
                continue
        result.append(hd)
    return np.mean(result)


class MetricReporter(object):
    """
    Collect and report values
        self.collect_value() collects value in `report_data_dict`, which is structured as:
            self.report_data_dict = {'value_name_A': [A1, A2, ...], ... }

        self.summarise() construct the report dictionary if called, which is structured as:
            self.report = {'value_name_A': {'mean': A_mean,
                                            'std': A_std,
                                            'list': [A1, A2, ...]}
                            }
    """
    def __init__(self, id_list, save_dir, save_name='analysis_results'):
        self.id_list = id_list
        self.save_dir = save_dir
        self.save_name = save_name
        self.csv_path = self.save_dir + f'/{self.save_name}.csv'

        self.report_data_dict = {}
        self.report = {}

    def reset(self):
        self.report_data_dict = {}
        self.report = {}

    def collect(self, x):
        for name, value in x.items():
            if name not in self.report_data_dict.keys():
                self.report_data_dict[name] = []
            self.report_data_dict[name].append(value)

    def summarise(self):
        # summarise aggregated results to form the report dict
        for name in self.report_data_dict:
            self.report[name] = {
                'mean': np.mean(self.report_data_dict[name]),
                'std': np.std(self.report_data_dict[name]),
                'list': self.report_data_dict[name]
            }

    def save_mean_std(self):
        report_mean_std = {}
        for metric_name in self.report:
            report_mean_std[metric_name + '_mean'] = self.report[metric_name]['mean']
            report_mean_std[metric_name + '_std'] = self.report[metric_name]['std']
        # save to CSV
        save_dict_to_csv(report_mean_std, self.csv_path)

    def save_df(self):
        # method_column = [str(model_name)] * len(self.id_list)
        # df_dict = {'Method': method_column, 'ID': self.id_list}
        df_dict = {'ID': self.id_list}
        for metric_name in self.report:
            df_dict[metric_name] = self.report[metric_name]['list']

        df = pd.DataFrame(data=df_dict)
        df.to_pickle(self.save_dir + f'/{self.save_name}_df.pkl')



def pca_metric(data_folder, epoch, crop_ratio, pca_order):
    """
    Calculate the pca metric for a given epoch
    data_folder: 'str' the folder where the data is stored
    epoch: 'int' the current epoch
    crop_ratio: 'float' the ratio of the center crop
    pca_order: 'int' the order of the pca component to be removed
    """

    data_folder = data_folder + '/' + str(epoch) + '/'

    # list all the files in the folderx

    file_list = os.listdir(data_folder)
    file_list.sort()

    # pca is not affected by the scale of the data
    # then we chunk the list grouped by the split of 'slice'

    from torchvision.transforms.functional import center_crop

    # get unique file names split by 'slice'
    unique_file_name = []
    for file in file_list:
        unique_file_name.append(file.split('acquisition')[0])
    unique_file_name = list(set(unique_file_name))

    # then use the unique file name to chunk the file list
    chunked_file_list = []
    for file_name in unique_file_name:
        temp = []
        for file in file_list:
            if file_name in file:
                temp.append(file)
        chunked_file_list.append(temp)

    # they are now 'grouped' by the file name and pseudo slice number
    pca_1_src_list = []
    pca_1_warped_src_list = []
    pca_2_src_list = []
    pca_2_warped_src_list = []
    
    # we then load the data for each chunk and calculate the pca metric
    for chunk in chunked_file_list:
        # create an empty dict of data
        data_gathered = {}
        data_gathered['src'] = []
        data_gathered['warped_src'] = []
        for file in chunk:
            data = torch.load(data_folder + file)
            # and also with the center cropping size as a parameter (ratio of raw image)
            for k in data.keys():
                # use torch enter crop to crop the image
                data[k] = center_crop(torch.tensor(data[k]), int(data[k][0,0].shape[-1]*crop_ratio)).flatten()
                data_gathered[k].append(data[k])
            

        # now in the chunk, we have two keys: src and warped_src
        # we then calculate theeach key
        cor_src = torch.corrcoef(torch.stack(data_gathered['src']))
        cor_warped_src = torch.corrcoef(torch.stack(data_gathered['warped_src']))
        _,pca_src,_ = torch.svd(cor_src)
        _,pca_warped_src,_ = torch.svd(cor_warped_src)

        
        #print(pca_src)
        #print(pca_warped_src)
        G_src = sum(pca_src)
        G_warped_src = sum(pca_warped_src)

        pca_1_src = G_src - sum(pca_src[:pca_order])
        pca_1_warped_src = G_warped_src - sum(pca_warped_src[:pca_order])

        # pca_2 is the weighted sum of all pca components, the weight is the order of the pca component
        pca_2_src = sum([pca_src[i]*(i+1) for i in range(len(pca_src))])
        pca_2_warped_src = sum([pca_warped_src[i]*(i+1) for i in range(len(pca_warped_src))])

        if False:
            print('pca_1_src: ', pca_1_src)
            print('pca_1_warped_src: ', pca_1_warped_src)
            print('pca_2_src: ', pca_2_src)
            print('pca_2_warped_src: ', pca_2_warped_src)

        pca_1_src_list.append(pca_1_src)
        pca_1_warped_src_list.append(pca_1_warped_src)
        pca_2_src_list.append(pca_2_src)
        pca_2_warped_src_list.append(pca_2_warped_src)
        
        if False:
            #plot a log scale pca metric by scatter plot
            plt.scatter(np.arange(len(pca_src)),pca_src)
            plt.scatter(np.arange(len(pca_warped_src)),pca_warped_src)

            #plt.yscale('log')
            # plot legend
            plt.legend(['src','warped_src'])
            plt.show()

    # gather the mean and variance of the pca metric
    pca_1_src_mean = np.mean(pca_1_src_list)
    pca_1_src_var = np.var(pca_1_src_list)
    pca_1_warped_src_mean = np.mean(pca_1_warped_src_list)
    pca_1_warped_src_var = np.var(pca_1_warped_src_list)
    pca_2_src_mean = np.mean(pca_2_src_list)
    pca_2_src_var = np.var(pca_2_src_list)
    pca_2_warped_src_mean = np.mean(pca_2_warped_src_list)
    pca_2_warped_src_var = np.var(pca_2_warped_src_list)

    # also save the raw data to a csv file with columns as pca_1_src, pca_1_warped_src, pca_2_src, pca_2_warped_src
    raw_data = {'pca_1_src':pca_1_src_list, 'pca_1_warped_src':pca_1_warped_src_list,
                'pca_2_src':pca_2_src_list, 'pca_2_warped_src':pca_2_warped_src_list}
    
    # save them in the form of this!
    out = {'pca_1_src_mean':pca_1_src_mean, 'pca_1_src_var':pca_1_src_var, 
           'pca_1_warped_src_mean':pca_1_warped_src_mean, 'pca_1_warped_src_var':pca_1_warped_src_var,
            'pca_2_src_mean':pca_2_src_mean, 'pca_2_src_var':pca_2_src_var,
            'pca_2_warped_src_mean':pca_2_warped_src_mean, 'pca_2_warped_src_var':pca_2_warped_src_var}
    return out, raw_data