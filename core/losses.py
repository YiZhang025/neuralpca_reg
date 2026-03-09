import math
import numpy as np
import torch
from torch import nn as nn
from core.utils import diff
import torch.nn.functional as F

def ncc(x, y):
    """
    deprecated!!! 
    """
    """ Global Normalised Cross Correlation (atm. only for channel=1) """
    x = x.view(x.shape[0], -1)
    y = y.view(y.shape[0], -1)

    x_ = x - x.mean(dim=1, keepdim=True)  # (N, 1)
    y_ = y - y.mean(dim=1, keepdim=True)  # (N, 1)

    with torch.cuda.amp.autocast(enabled=False):  # compute in float32 to avoid overflow
        x_var = x_.square().sum(dim=1)
        y_var = y_.square().sum(dim=1)
        cov2 = (x_ * y_).sum(dim=1).square()
        ncc = cov2 / (x_var * y_var + 1e-5)
    return -ncc.mean()

class NCC:
    """
    Local (over window) normalized cross correlation loss.
    """

    def __init__(self, win=None, device="cuda"):
        self.win = win
        self.device = device

    def loss(self, y_true, y_pred):

        Ii = y_true
        Ji = y_pred

        # get dimension of volume
        # assumes Ii, Ji are sized [batch_size, *vol_shape, nb_feats]
        ndims = len(list(Ii.size())) - 2
        assert ndims in [1, 2, 3], "volumes should be 1 to 3 dimensions. found: %d" % ndims

        # set window size
        win = [9] * ndims if self.win is None else self.win

        # compute filters
        sum_filt = torch.ones([1, 1, *win]).to(self.device)

        pad_no = math.floor(win[0] / 2)

        if ndims == 1:
            stride = (1)
            padding = (pad_no)
        elif ndims == 2:
            stride = (1, 1)
            padding = (pad_no, pad_no)
        else:
            stride = (1, 1, 1)
            padding = (pad_no, pad_no, pad_no)

        # get convolution function
        conv_fn = getattr(F, 'conv%dd' % ndims)

        # compute CC squares
        I2 = Ii * Ii
        J2 = Ji * Ji
        IJ = Ii * Ji

        I_sum = conv_fn(Ii, sum_filt, stride=stride, padding=padding)
        J_sum = conv_fn(Ji, sum_filt, stride=stride, padding=padding)
        I2_sum = conv_fn(I2, sum_filt, stride=stride, padding=padding)
        J2_sum = conv_fn(J2, sum_filt, stride=stride, padding=padding)
        IJ_sum = conv_fn(IJ, sum_filt, stride=stride, padding=padding)

        win_size = np.prod(win)
        u_I = I_sum / win_size
        u_J = J_sum / win_size

        cross = IJ_sum - u_J * I_sum - u_I * J_sum + u_I * u_J * win_size
        I_var = I2_sum - 2 * u_I * I_sum + u_I * u_I * win_size
        J_var = J2_sum - 2 * u_J * J_sum + u_J * u_J * win_size

        cc = cross * cross / (I_var * J_var + 1e-5)

        return -torch.mean(cc)


def diffusion_loss(x: torch.Tensor, spatial_weight: torch.Tensor = None):
    """ L2 regularisation loss"""
    ndims = x.size()[1]
    derives = torch.cat([diff(x, dim=i) for i in range(ndims)], dim=1)
    loss = derives.pow(2).sum(dim=1, keepdim=True)
    if spatial_weight is not None:
        assert loss.size() == spatial_weight.size()
        loss = loss * spatial_weight
    return loss.mean()

class MILossGaussian(nn.Module):

    """
    Mutual information loss using Gaussian kernel in KDE
    """
    def __init__(self, config):
        super(MILossGaussian, self).__init__()

        self.vmin = config.vmin
        self.vmax = config.vmax
        self.sample_ratio = config.sample_ratio
        self.normalised = config.normalised

        # set the std of Gaussian kernel so that FWHM is one bin width
        bin_width = (self.vmax - self.vmin) / config.num_bins
        self.sigma = bin_width * (1/(2 * math.sqrt(2 * math.log(2))))

        # set bin edges
        self.num_bins = config.num_bins
        self.bins = torch.linspace(self.vmin, self.vmax, self.num_bins, requires_grad=False).unsqueeze(1)

    def _compute_joint_prob(self, x, y):
        """
        Compute joint distribution and entropy
        Input shapes (N, 1, prod(sizes))
        """
        # cast bins
        self.bins = self.bins.type_as(x)

        # calculate Parzen window function response (N, #bins, H*W*D)
        win_x = torch.exp(-(x - self.bins) ** 2 / (2 * self.sigma ** 2))
        win_x = win_x / (math.sqrt(2 * math.pi) * self.sigma)
        win_y = torch.exp(-(y - self.bins) ** 2 / (2 * self.sigma ** 2))
        win_y = win_y / (math.sqrt(2 * math.pi) * self.sigma)

        # calculate joint histogram batch
        hist_joint = win_x.bmm(win_y.transpose(1, 2))  # (N, #bins, #bins)

        # normalise joint histogram to get joint distribution
        hist_norm = hist_joint.flatten(start_dim=1, end_dim=-1).sum(dim=1) + 1e-5
        p_joint = hist_joint / hist_norm.view(-1, 1, 1)  # (N, #bins, #bins) / (N, 1, 1)

        return p_joint

    def forward(self, x, y):
        """
        Calculate (Normalised) Mutual Information Loss.

        Args:
            x: (torch.Tensor, size (N, 1, *sizes))
            y: (torch.Tensor, size (N, 1, *sizes))

        Returns:
            (Normalise)MI: (scalar)
        """
        if self.sample_ratio < 1.:
            # random spatial sampling with the same number of pixels/voxels
            # chosen for every sample in the batch
            numel_ = np.prod(x.size()[2:])
            idx_th = int(self.sample_ratio * numel_)
            idx_choice = torch.randperm(int(numel_))[:idx_th]

            x = x.view(x.size()[0], 1, -1)[:, :, idx_choice]
            y = y.view(y.size()[0], 1, -1)[:, :, idx_choice]
        # make sure the sizes are (N, 1, prod(sizes))
        x = x.flatten(start_dim=2, end_dim=-1)
        y = y.flatten(start_dim=2, end_dim=-1)
        # compute joint distribution
        p_joint = self._compute_joint_prob(x, y)

        # marginalise the joint distribution to get marginal distributions
        # batch size in dim0, x bins in dim1, y bins in dim2
        p_x = torch.sum(p_joint, dim=2)
        p_y = torch.sum(p_joint, dim=1)
        # calculate entropy
        ent_x = - torch.sum(p_x * torch.log(p_x + 1e-5), dim=1)  # (N,1)
        ent_y = - torch.sum(p_y * torch.log(p_y + 1e-5), dim=1)  # (N,1)
        ent_joint = - torch.sum(p_joint * torch.log(p_joint + 1e-5), dim=(1, 2))  # (N,1)

        if self.normalised:
            return -torch.mean((ent_x + ent_y) / ent_joint)
        else:
            return -torch.mean(ent_x + ent_y - ent_joint)
        
class PCALoss(nn.Module):
    """
    The PCA based loss function for the registration task.
    
    Args:
        rank (int): The rank of the PCA decomposition.

    Returns:
        Scalar value of the loss function.
    """
    def __init__(self, rank = 3):
        super(PCALoss, self).__init__()

        self.rank = rank # the rank of the PCA decomposition to be used for another loss...

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): The input tensor of shape (N, 1, H, W) already

        """

        #x = x.permute(1, 0, 2, 3).contiguous() # (N, 1, H, W)
        x = x.reshape(x.shape[0], -1)
        x_corr = torch.corrcoef(x) # (N, N)
        # calculate the svd/evd of the correlation matrix to get the eigvals
        U,S,V = torch.linalg.svd(x_corr)
        # we only need the value of S times the order
        # that is S_i * i
        D_pca_2 = torch.sum(S * torch.arange(1, len(S)+1, device = S.device))
        #print(S)
        #D_pca_1 = torch.sum(S[self.rank-1:]* torch.arange(1, len(S)-1, device = S.device))
        return D_pca_2

def cyclic_loss(disp):
    return (torch.mean((torch.sum(disp, 0))**2))**0.5


def relax_loss(pred, gt, weight):
    # this is the relax loss function, with a weight indicating the air
    return torch.mean((((pred - gt)*weight)**2).sum() / weight.sum())

        

    