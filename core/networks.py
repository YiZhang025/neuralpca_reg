import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import List, Optional, Tuple

from core.sim_terms import SSDSimilarity, NCCSimilarity, NMISimilarity
from core.reg_terms import CNNRegulariser
from core.transformations import warp_fn
from core.utils import interpolate_nd, convNd

class ParameterizedDisplacementField(nn.Module):
    """
    基于参数优化的位移场类
    直接使用 nn.Parameter 来优化位移场，替代神经网络预测
    """
    def __init__(self,
                 ndim: int,
                 size: List[int],
                 num_images: int = 1,
                 init_mode: str = 'random',
                 init_scale: float = 100):
        """
        初始化参数化位移场
        
        Args:
            ndim: 位移场维度 (2D 或 3D)
            size: 图像尺寸 [H, W] 或 [H, W, D]
            num_images: 图像数量（用于groupwise配准）
            init_mode: 初始化模式 ('identity', 'zero', 'random')
            init_scale: 随机初始化的缩放因子
        """
        super(ParameterizedDisplacementField, self).__init__()
        
        self.ndim = ndim
        self.size = size
        self.num_images = num_images
        
        # 创建位移场参数
        # 形状: (num_images, ndim, *size)
        if init_mode == 'identity':
            init_disp = torch.zeros(num_images, ndim, *size)
        elif init_mode == 'zero':
            init_disp = torch.zeros(num_images, ndim, *size)
        elif init_mode == 'random':
            init_disp = torch.randn(num_images, ndim, *size) * init_scale
        else:
            raise ValueError(f"不支持的初始化模式: {init_mode}")
        
        # 将位移场注册为可学习参数
        self.displacement = nn.Parameter(init_disp)
        
        # 创建归一化网格
        grid = torch.meshgrid([torch.linspace(-1, 1, s) for s in size])
        grid = torch.stack(grid, 0).requires_grad_(False)
        self.register_buffer('grid', grid)
    
    def forward(self, src):
        """
        前向传播，返回位移场
        
        Args:
            src: 源图像，形状为 (B, num_images, *size) 或 (B, num_images, *size)
            
        Returns:
            displacement: 当前位移场，形状为 (num_images*ndim, *size)
        """
        batch_size = src.shape[0]
        
        # 扩展位移场到指定批次大小并重塑以匹配现有接口
        disp = self.displacement.unsqueeze(0).expand(batch_size, -1, -1, *self.size)
       
        
        disp_reshaped = disp.view(self.ndim*self.num_images, *self.size)
        
        return [disp_reshaped]  # 返回列表以匹配现有接口

class UNetGroup(nn.Module):
    r"""
    Adapted from the U-net used in VoxelMorph:
    https://github.com/voxelmorph/voxelmorph/blob/master/pytorch/model.py
    Now the model takes (B,C,H,W) as input, where C actually denotes the number of 2D images

    """
    def __init__(self,
                 ndim,
                 inchannel = 11,
                 enc_channels=(16, 32, 32, 32, 32),
                 dec_channels=(32, 32, 32, 32),
                 out_channels=(16, 16),
                 conv_before_out=True
                 ):
        super(UNetGroup, self).__init__()

        self.ndim = ndim
        self.inchannel = inchannel

        # encoder layers
        self.enc = nn.ModuleList()
        for i in range(len(enc_channels)):
            in_ch = self.inchannel if i == 0 else enc_channels[i - 1]
            stride = 1 if i == 0 else 2
            self.enc.append(
                nn.Sequential(
                    convNd(ndim, in_ch, enc_channels[i], stride=stride, a=0.2),
                    #nn.InstanceNorm2d(enc_channels[i]),
                    nn.LeakyReLU(0.2)
                )
            )

        # decoder layers
        self.dec = nn.ModuleList()
        for i in range(len(dec_channels)):
            in_ch = enc_channels[-1] if i == 0 else dec_channels[i-1] + enc_channels[-i-1]
            self.dec.append(
                nn.Sequential(
                    convNd(ndim, in_ch, dec_channels[i], a=0.2),
                    #nn.InstanceNorm2d(dec_channels[i]),
                    nn.LeakyReLU(0.2)
                )
            )

        # upsampler
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')

        # (optional) conv layers before prediction
        if conv_before_out:
            self.out_layers = nn.ModuleList()
            for i in range(len(out_channels)):
                in_ch = dec_channels[-1] + enc_channels[0] if i == 0 else out_channels[i-1]
                self.out_layers.append(
                    nn.Sequential(
                        convNd(ndim, in_ch, out_channels[i], a=0.2),  # stride=1
                        nn.LeakyReLU(0.2)
                    )
                )

            # final prediction layer with additional conv layers
            self.out_layers.append(
                convNd(ndim, out_channels[-1], ndim*self.inchannel)
            )

        else:

            # final prediction layer without additional conv layers
            self.out_layers = nn.ModuleList()
            self.out_layers.append(
                convNd(ndim, dec_channels[-1] + enc_channels[0], ndim*self.inchannel)
            )

    def forward(self, src):
        x = src # src is of shape (B,C,H,W), while normally we take B = 1

        # encoder
        fm_enc = [x]
        for enc in self.enc:
            fm_enc.append(enc(fm_enc[-1]))

        # decoder: conv + upsample + concatenate skip-connections (to full resolution)
        dec_out = fm_enc[-1]
        for i, dec in enumerate(self.dec):
            dec_out = dec(dec_out)
            dec_out = self.upsample(dec_out)
            dec_out = torch.cat([dec_out, fm_enc[-2-i]], dim=1)

        # further convs and prediction
        y = dec_out
        for out_layer in self.out_layers:
            y = out_layer(y)
        return [y]


class UNet(nn.Module):
    r"""
    Adapted from the U-net used in VoxelMorph:
    https://github.com/voxelmorph/voxelmorph/blob/master/pytorch/model.py
    """
    def __init__(self,
                 ndim,
                 enc_channels=(16, 32, 32, 32, 32),
                 dec_channels=(32, 32, 32, 32),
                 out_channels=(16, 16),
                 conv_before_out=True
                 ):
        super(UNet, self).__init__()

        self.ndim = ndim

        # encoder layers
        self.enc = nn.ModuleList()
        for i in range(len(enc_channels)):
            in_ch = 2 if i == 0 else enc_channels[i - 1]
            stride = 1 if i == 0 else 2
            self.enc.append(
                nn.Sequential(
                    convNd(ndim, in_ch, enc_channels[i], stride=stride, a=0.2),
                    nn.LeakyReLU(0.2)
                )
            )

        # decoder layers
        self.dec = nn.ModuleList()
        for i in range(len(dec_channels)):
            in_ch = enc_channels[-1] if i == 0 else dec_channels[i-1] + enc_channels[-i-1]
            self.dec.append(
                nn.Sequential(
                    convNd(ndim, in_ch, dec_channels[i], a=0.2),
                    nn.LeakyReLU(0.2)
                )
            )

        # upsampler
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')

        # (optional) conv layers before prediction
        if conv_before_out:
            self.out_layers = nn.ModuleList()
            for i in range(len(out_channels)):
                in_ch = dec_channels[-1] + enc_channels[0] if i == 0 else out_channels[i-1]
                self.out_layers.append(
                    nn.Sequential(
                        convNd(ndim, in_ch, out_channels[i], a=0.2),  # stride=1
                        nn.LeakyReLU(0.2)
                    )
                )

            # final prediction layer with additional conv layers
            self.out_layers.append(
                convNd(ndim, out_channels[-1], ndim)
            )

        else:

            # final prediction layer without additional conv layers
            self.out_layers = nn.ModuleList()
            self.out_layers.append(
                convNd(ndim, dec_channels[-1] + enc_channels[0], ndim)
            )

    def forward(self, tar, src):
        x = torch.cat((tar, src), dim=1)

        # encoder
        fm_enc = [x]
        for enc in self.enc:
            fm_enc.append(enc(fm_enc[-1]))

        # decoder: conv + upsample + concatenate skip-connections (to full resolution)
        dec_out = fm_enc[-1]
        for i, dec in enumerate(self.dec):
            dec_out = dec(dec_out)
            dec_out = self.upsample(dec_out)
            dec_out = torch.cat([dec_out, fm_enc[-2-i]], dim=1)

        # further convs and prediction
        y = dec_out
        for out_layer in self.out_layers:
            y = out_layer(y)
        return [y]

class UNetMapping(nn.Module):
    r"""
    Adapted from the U-net used in VoxelMorph:
    https://github.com/voxelmorph/voxelmorph/blob/master/pytorch/model.py
    """
    def __init__(self,
                 ndim,
                 inchannel = 22,
                 enc_channels=(16, 32, 32, 32, 32),
                 dec_channels=(32, 32, 32, 32),
                 out_channels=(16, 16),
                 conv_before_out=True,
                 n_params_signal = 3,
                 ):
        super(UNetMapping, self).__init__()

        self.ndim = ndim
        self.inchannel = inchannel
        self.n_params_signal = n_params_signal
        # encoder layers
        self.enc = nn.ModuleList()
        for i in range(len(enc_channels)):
            in_ch = self.inchannel if i == 0 else enc_channels[i - 1]
            stride = 1 if i == 0 else 2
            self.enc.append(
                nn.Sequential(
                    convNd(ndim, in_ch, enc_channels[i], stride=stride, a=0.2),
                    nn.LeakyReLU(0.2)
                )
            )

        # decoder layers
        self.dec = nn.ModuleList()
        for i in range(len(dec_channels)):
            in_ch = enc_channels[-1] if i == 0 else dec_channels[i-1] + enc_channels[-i-1]
            self.dec.append(
                nn.Sequential(
                    convNd(ndim, in_ch, dec_channels[i], a=0.2),
                    nn.LeakyReLU(0.2)
                )
            )

        # upsampler
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')

        # (optional) conv layers before prediction
        if conv_before_out:
            self.out_layers = nn.ModuleList()
            for i in range(len(out_channels)):
                in_ch = dec_channels[-1] + enc_channels[0] if i == 0 else out_channels[i-1]
                self.out_layers.append(
                    nn.Sequential(
                        convNd(ndim, in_ch, out_channels[i], a=0.2),  # stride=1
                        nn.LeakyReLU(0.2)
                    )
                )

            # final prediction layer with additional conv layers
            self.out_layers.append(
                convNd(ndim, out_channels[-1], self.n_params_signal)
            )

        else:

            # final prediction layer without additional conv layers
            self.out_layers = nn.ModuleList()
            self.out_layers.append(
                convNd(ndim, dec_channels[-1] + enc_channels[0], self.n_params_signa)
            )

    def forward(self, src):
        x = src

        # encoder
        fm_enc = [x]
        for enc in self.enc:
            fm_enc.append(enc(fm_enc[-1]))

        # decoder: conv + upsample + concatenate skip-connections (to full resolution)
        dec_out = fm_enc[-1]
        for i, dec in enumerate(self.dec):
            dec_out = dec(dec_out)
            dec_out = self.upsample(dec_out)
            dec_out = torch.cat([dec_out, fm_enc[-2-i]], dim=1)

        # further convs and prediction
        y = dec_out
        for out_layer in self.out_layers:
            y = out_layer(y)
        return y

class T1MappingNet(UNetMapping):
    """
    T1 Mapping Network Based on U-Net architecture
    Signal model: s(t) = A * (1 - exp(-t/T1))
    
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.activ_A = torch.nn.Softplus() 
        self.activ_k = torch.nn.Softplus()
        self.activ_T1 = torch.nn.Softplus() 

    @staticmethod
    def signal_model(t, pmap):
        s = (1 - pmap[:, [1], ...] * torch.exp(-t / pmap[:, [2], ...])) * pmap[:, [0], ...]
        return s

    @staticmethod
    def get_air_mask(image, percentage=0.1):
        with torch.no_grad():
            # maximal signal intensity during relaxation of each pixel
            recovered_signal = torch.amax(image, dim=1, keepdim=True)
            # maximal signal intensity among all pixels
            signal_max = torch.amax(recovered_signal, dim=(2, 3), keepdim=True)
            air = recovered_signal < signal_max * percentage
        return air.float()

    @staticmethod
    def get_t_pred(pmap):
        return (pmap[:, [1], ...] - 1.) * pmap[:, [2], ...]

    def forward(self, x):
        out = super().forward(x)
        A = self.activ_A(out[:, [0], :, :]) #- torch.tensor(1.5)
        k = self.activ_k(out[:, [1], :, :]) + 1. # 
        T1 = self.activ_T1(out[:, [2], :, :]) + 0.2# -torch.tensor(0.8)
        return torch.cat((A, k, T1), dim=1)



class GraDIRN(nn.Module):
    r"""
    Gradient Descent Based Image Registration Network

    `num_blocks` is a list of number of blocks in each resolution.
    The similarity and regulariser blocks are each a nn.ModuleList of nn.ModuleList(s),
    each list for one resolution:
    `[
    [block1, block2, ..., block_<num_blocks[0]>],
    [block1, block2, ..., block_<num_blocks[1]>],
    ...]`
    """
    def __init__(self,
                 ndim,
                 size,
                 init_mode='identity',
                 num_blocks=(3, 3, 3),
                 num_repeat=(1, 1, 1),
                 scale_step_size=True,
                 tau_config=None,
                 similarity='ssd',
                 similarity_config=None,
                 regulariser_config=None,
                 nmi_config=None,
                 ):
        super(GraDIRN, self).__init__()

        self.ndim = ndim
        self.init_mode = init_mode
        self.num_blocks = num_blocks  # number of blocks per resolution
        self.num_repeat = num_repeat  # number of times blocks are repeated per resolution
        self.num_resolutions = len(num_blocks)

        self.tau_config = tau_config
        self.similarity_config = similarity_config
        self.regulariser_config = regulariser_config
        self.nmi_config = nmi_config

        if scale_step_size:
            # scale the initial tau with 1/(number_or_blocks)
            step_size_scale = 1 / (sum([a*b for a, b in zip(num_blocks, num_repeat)]) + 1)
            self.tau_config.init = step_size_scale * self.tau_config.init

        # configure similarity term and regulariser term
        self.SIMILARITY = {'ssd': SSDSimilarity, 'ncc': NCCSimilarity, 'nmi': NMISimilarity}[similarity]
        
        self.REGULARISER = CNNRegulariser
        self.reg_input_images = self.regulariser_config.input_images

        # main blocks
        self.sim_blocks = nn.ModuleList()
        self.reg_blocks = nn.ModuleList()
        for nb in self.num_blocks:
            # NMI needs additional input 
            if similarity == 'nmi':
                self.sim_blocks.append(nn.ModuleList([self.SIMILARITY(self.tau_config, self.nmi_config) for _ in range(nb)]))
            else:
                self.sim_blocks.append(nn.ModuleList([self.SIMILARITY(self.tau_config) for _ in range(nb)]))
            self.reg_blocks.append(nn.ModuleList([self.REGULARISER(self.regulariser_config) for _ in range(nb)]))

        # initialise grids
        for lvl in range(self.num_resolutions):
            grid = self.get_norm_grid([s // 2**lvl for s in size])
            self.register_buffer(f'grid_lvl{self.num_resolutions - lvl - 1}', grid)

    @staticmethod
    def get_norm_grid(size):
        grid = torch.meshgrid([torch.linspace(-1, 1, s) for s in size])
        grid = torch.stack(grid, 0).requires_grad_(False)  # (ndims, *size)
        return grid

    def forward(self, tars: list, srcs: list):
        """" Input `tars` and `srcs` are list of images with increasing resolution """
        # initialise disp
        device = tars[0].device
        #disp can be intialized with learned parameters?
        disp = torch.zeros(tars[0].shape[0], self.ndim, *tars[0].shape[2:], device=device)

        disps = []

        for lvl in range(self.num_resolutions):
            for sim_block, reg_block in zip(self.sim_blocks[lvl], self.reg_blocks[lvl]):
                for _ in range(self.num_repeat[lvl]):  # repeating blocks
                    tar, src = tars[lvl], srcs[lvl]

                    # similarity step
                    # locally reverse Lightning's torch.set_grad_enabled(False) context during validation
                    with torch.set_grad_enabled(True):
                        disp.requires_grad_()
                        warped_src = warp_fn(src, disp, getattr(self, f'grid_lvl{lvl}'), backwards_grad=True)
                        sim_step = sim_block(tar, warped_src, disp)

                    # regulariser step
                    if self.reg_input_images == 'explicit':
                        reg_input = torch.cat((disp, tar, warped_src), dim=1)
                    elif self.reg_input_images == 'implicit':
                        reg_input = torch.cat((disp, tar, src), dim=1)
                    else:
                        reg_input = disp
                    reg_step = reg_block(reg_input)

                    # taking the optimisation steps
                    disp = disp - sim_step - reg_step
                    disps.append(disp)

            if lvl < self.num_resolutions - 1:
                disp = interpolate_nd(disp, scale_factor=2.) * 2.
        return disps


## TODO: RC-VM is not implemented yet but RC-CNN is implemented

# First we define the Conv-RNN block as the proposed GRU unit
class RNN(nn.Module):
    def __init__(self, channels_input, out_channels_l1, out_channels_l2, out_channels_l3, channels_output,
                  gru_type, gru_gates, args_):
        super(RNN, self).__init__()
        self.input_layer = nn.Conv2d(channels_input, out_channels_l1, kernel_size=3, stride=1, padding=1)
        self.conv_layer_2 = nn.Conv2d(out_channels_l1, out_channels_l2, kernel_size=3, stride=1, padding=1)
        self.conv_layer_3 = nn.Conv2d(out_channels_l2, out_channels_l3, kernel_size=3, stride=1, padding=1)
        self.output_layer = nn.Conv2d(out_channels_l3, channels_output, kernel_size=1, stride=1, padding=0)
        self.relu = nn.LeakyReLU(0.2)
        #to add: GRU type
        if gru_type == 'conv':
            self.gru_layer_1 = Conv2dGRU(in_channels=out_channels_l1, hidden_channels=out_channels_l1, num_layers=1)
            self.gru_layer_2 = Conv2dGRU(in_channels=out_channels_l3, hidden_channels=out_channels_l3, num_layers=1)
        elif gru_type == 'linear':
            self.gru_layer_1 = nn.GRU(out_channels_l1, out_channels_l1)
            self.gru_layer_2 = nn.GRU(out_channels_l3, out_channels_l3)
        else:
            raise NotImplementedError

        self.gru_1_channelSize = out_channels_l1
        self.gru_2_channelSize = out_channels_l3
        self.size_c1 = out_channels_l1
        self.size_c3 = out_channels_l3
        self.gru_type = gru_type
        # keep the same
        self.gru_gates = gru_gates
        self.args = args_
        print('Activated GRU Units:' + str(self.gru_gates))

    def __setGruShapes__(self, x):
        # shape is 1-channel image of HxW
        shape_input = x[0,0].size()
        shape_gru_1 = [len(x)] + list(shape_input) + [self.size_c1]
        shape_gru_2 = [len(x)] + list(shape_input) + [self.size_c3]
        permute_list_forw = [0] + [dim for dim in range(2, len(shape_input)+2)] + [1]
        permute_list_back = [0] + [-1] + [dim for dim in range(1, len(shape_input)+1)]
        self.shape_gru_1 = shape_gru_1
        self.shape_gru_2 = shape_gru_2
        self.permute_forward = permute_list_forw
        self.permute_backward =permute_list_back

    def __forwardGRU__(self, x, hs, gru_layer, sizeGRUforward, sizeGRUbackward):
        h1_gru = x.permute(self.permute_forward).contiguous().view(-1, sizeGRUforward).unsqueeze(0)
        h1_gru1, hs = gru_layer(h1_gru, hs)
        h1_gru = h1_gru1.squeeze(0).view(sizeGRUbackward).permute(self.permute_backward).contiguous()
        return h1_gru, hs

    def forward(self, input, hidden_states):
        if self.gru_type == 'linear':
            self.__setGruShapes__(input)
        
        h1 = self.input_layer(input)
        h1 = self.relu(h1)
        if self.gru_gates[0] == 0:
            h1_gru = h1
            # for the ablation of removing recurrent connections
            # and create a zero tensor for the hidden state as the same size of h1
            hidden_states[0] = torch.zeros_like(h1)
        else:
            if self.gru_type == 'linear':
                h1_gru, hidden_states[0] = self.__forwardGRU__(h1, hidden_states[0], self.gru_layer_1, self.gru_1_channelSize, self.shape_gru_1)
            
            elif self.gru_type == 'conv':
                h1_gru, hidden_states[0] = self.gru_layer_1(h1, previous_state = hidden_states[0])
            else:
                raise NotImplementedError('GRU type not implemented')
        h2 = self.conv_layer_2(h1_gru)
        h2 = self.relu(h2)
        h3 = self.conv_layer_3(h2)
        h3 = self.relu(h3)
        if self.gru_gates[1] == 0:
            h2_gru = h3
            hidden_states[1] = torch.zeros_like(h3)
        else:
            if self.gru_type == 'linear':
                h2_gru, hidden_states[1] = self.__forwardGRU__(h3, hidden_states[1], self.gru_layer_2, self.gru_2_channelSize, self.shape_gru_2)
            elif self.gru_type == 'conv':
                h2_gru, hidden_states[1] = self.gru_layer_2(h3, hidden_states[1])
            else:
                raise NotImplementedError('GRU type not implemented')                
        output = self.output_layer(h2_gru)
        return output, hidden_states



class RNN_3D(nn.Module):
    def __init__(self, channels_input, out_channels_l1, out_channels_l2, out_channels_l3, channels_output,
                  gru_type, args_):
        super(RNN_3D, self).__init__()
        self.input_layer = nn.Conv3d(channels_input, out_channels_l1, kernel_size=3, stride=1, padding=1)
        self.conv_layer_2 = nn.Conv3d(out_channels_l1, out_channels_l2, kernel_size=3, stride=1, padding=1)
        self.conv_layer_3 = nn.Conv3d(out_channels_l2, out_channels_l3, kernel_size=3, stride=1, padding=1)
        self.output_layer = nn.Conv3d(out_channels_l3, channels_output, kernel_size=1, stride=1, padding=0)
        self.relu = nn.LeakyReLU(0.2)
        #to add: GRU type
        if gru_type == 'conv':
            self.gru_layer_1 = Conv3dGRU(in_channels=out_channels_l1, hidden_channels=out_channels_l1, num_layers=1)
            self.gru_layer_2 = Conv3dGRU(in_channels=out_channels_l3, hidden_channels=out_channels_l3, num_layers=1)
        elif gru_type == 'linear':
            self.gru_layer_1 = nn.GRU(out_channels_l1, out_channels_l1)
            self.gru_layer_2 = nn.GRU(out_channels_l3, out_channels_l3)
        else:
            raise NotImplementedError

        self.gru_1_channelSize = out_channels_l1
        self.gru_2_channelSize = out_channels_l3
        self.size_c1 = out_channels_l1
        self.size_c3 = out_channels_l3
        self.gru_type = gru_type
        # keep the same
        self.gru_gates = [0,1]
        self.args = args_
        print('Activated GRU Units:' + str(self.gru_gates))

    def __setGruShapes__(self, x):
        # shape is 1-channel image of HxW
        shape_input = x[0,0].size()
        shape_gru_1 = [len(x)] + list(shape_input) + [self.size_c1]
        shape_gru_2 = [len(x)] + list(shape_input) + [self.size_c3]
        permute_list_forw = [0] + [dim for dim in range(2, len(shape_input)+2)] + [1]
        permute_list_back = [0] + [-1] + [dim for dim in range(1, len(shape_input)+1)]
        self.shape_gru_1 = shape_gru_1
        self.shape_gru_2 = shape_gru_2
        self.permute_forward = permute_list_forw
        self.permute_backward =permute_list_back

    def __forwardGRU__(self, x, hs, gru_layer, sizeGRUforward, sizeGRUbackward):
        h1_gru = x.permute(self.permute_forward).contiguous().view(-1, sizeGRUforward).unsqueeze(0)
        h1_gru1, hs = gru_layer(h1_gru, hs)
        h1_gru = h1_gru1.squeeze(0).view(sizeGRUbackward).permute(self.permute_backward).contiguous()
        return h1_gru, hs

    def forward(self, input, hidden_states):
        if self.gru_type == 'linear':
            self.__setGruShapes__(input)
        
        h1 = self.input_layer(input)
        h1 = F.relu(h1)
        if self.gru_gates[0] == 0:
            h1_gru = h1
            # for the ablation of removing recurrent connections
            # and create a zero tensor for the hidden state as the same size of h1
            hidden_states[0] = torch.zeros_like(h1)
        else:
            if self.gru_type == 'linear':
                h1_gru, hidden_states[0] = self.__forwardGRU__(h1, hidden_states[0], self.gru_layer_1, self.gru_1_channelSize, self.shape_gru_1)
            
            elif self.gru_type == 'conv':
                h1_gru, hidden_states[0] = self.gru_layer_1(h1, previous_state = hidden_states[0])
            else:
                raise NotImplementedError('GRU type not implemented')
        h2 = self.conv_layer_2(h1_gru)
        h2 = self.relu(h2)
        h3 = self.conv_layer_3(h2)
        h3 = self.relu(h3)
        if self.gru_gates[1] == 0:
            h2_gru = h3
            hidden_states[1] = torch.zeros_like(h3)
        else:
            if self.gru_type == 'linear':
                h2_gru, hidden_states[1] = self.__forwardGRU__(h3, hidden_states[1], self.gru_layer_2, self.gru_2_channelSize, self.shape_gru_2)
            elif self.gru_type == 'conv':
                h2_gru, hidden_states[1] = self.gru_layer_2(h3, hidden_states[1])
            else:
                raise NotImplementedError('GRU type not implemented')                
        output = self.output_layer(h2_gru)
        return output, hidden_states
class Conv3dGRU(nn.Module):
    """3D Convolutional GRU Network."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: Optional[int] = None,
        num_layers: int = 2,
        gru_kernel_size= 1,
        orthogonal_initialization: bool = True,
        instance_norm: bool = False,
        dense_connect: int = 0,
        replication_padding: bool = True,
    ):
        """Inits :class:`Conv3dGRU`.

        Parameters
        ----------
        in_channels: int
            Number of input channels.
        hidden_channels: int
            Number of hidden channels.
        out_channels: Optional[int]
            Number of output channels. If None, same as in_channels. Default: None.
        num_layers: int
            Number of layers. Default: 2.
        gru_kernel_size: int
            Size of the GRU kernel. Default: 1.
        orthogonal_initialization: bool
            Orthogonal initialization is used if set to True. Default: True.
        instance_norm: bool
            Instance norm is used if set to True. Default: False.
        dense_connect: int
            Number of dense connections.
        replication_padding: bool
            If set to true replication padding is applied.
        """
        super().__init__()

        if out_channels is None:
            out_channels = in_channels

        self.num_layers = num_layers
        self.hidden_channels = hidden_channels
        self.dense_connect = dense_connect

        self.reset_gates = nn.ModuleList([])
        self.update_gates = nn.ModuleList([])
        self.out_gates = nn.ModuleList([])
        self.conv_blocks = nn.ModuleList([])
        
        # Create convolutional blocks
        for idx in range(num_layers + 1):
            in_ch = in_channels if idx == 0 else (1 + min(idx, dense_connect)) * hidden_channels
            out_ch = hidden_channels if idx < num_layers else out_channels
            padding = 0 if replication_padding else (2 if idx == 0 else 1)
            block: List[nn.Module] = []
            if replication_padding:
                if idx == 1:
                    block.append(nn.ReplicationPad3d(2))
                else:
                    block.append(nn.ReplicationPad3d(2 if idx == 0 else 1))
            block.append(
                nn.Conv3d(
                    in_channels=in_ch,
                    out_channels=out_ch,
                    kernel_size=5 if idx == 0 else 3,
                    dilation=(2 if idx == 1 else 1),
                    padding=padding,
                )
            )
            self.conv_blocks.append(nn.Sequential(*block))

        # Create GRU blocks
        for idx in range(num_layers):
            for gru_part in [self.reset_gates, self.update_gates, self.out_gates]:
                gru_block: List[nn.Module] = []
                if instance_norm:
                    gru_block.append(nn.InstanceNorm3d(2 * hidden_channels))
                gru_block.append(
                    nn.Conv3d(
                        in_channels=2 * hidden_channels,
                        out_channels=hidden_channels,
                        kernel_size=gru_kernel_size,
                        padding=gru_kernel_size // 2,
                    )
                )
                gru_part.append(nn.Sequential(*gru_block))

        if orthogonal_initialization:
            for reset_gate, update_gate, out_gate in zip(self.reset_gates, self.update_gates, self.out_gates):
                nn.init.orthogonal_(reset_gate[-1].weight)
                nn.init.orthogonal_(update_gate[-1].weight)
                nn.init.orthogonal_(out_gate[-1].weight)
                nn.init.constant_(reset_gate[-1].bias, -1.0)
                nn.init.constant_(update_gate[-1].bias, 0.0)
                nn.init.constant_(out_gate[-1].bias, 0.0)

    def forward(
        self,
        cell_input: torch.Tensor,
        previous_state: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Computes Conv3dGRU forward pass given tensors `cell_input` and `previous_state`.

        Parameters
        ----------
        cell_input: torch.Tensor
            Input tensor.
        previous_state: torch.Tensor
            Tensor of previous hidden state.

        Returns
        -------
        out, new_states: (torch.Tensor, torch.Tensor)
            Output and new states.
        """
        new_states: List[torch.Tensor] = []
        conv_skip: List[torch.Tensor] = []

        if previous_state is None:
            batch_size, spatial_size = cell_input.size(0), (cell_input.size(2), cell_input.size(3),cell_input.size(4))
            state_size = [batch_size, self.hidden_channels] + list(spatial_size) + [self.num_layers]
            previous_state = torch.zeros(*state_size, dtype=cell_input.dtype).to(cell_input.device)

        for idx in range(self.num_layers):
            if len(conv_skip) > 0:
                cell_input = F.relu(
                    self.conv_blocks[idx](torch.cat([*conv_skip[-self.dense_connect :], cell_input], dim=1)),
                    inplace=True,
                )
            else:
                cell_input = F.relu(self.conv_blocks[idx](cell_input), inplace=True)
            if self.dense_connect > 0:
                conv_skip.append(cell_input)

            stacked_inputs = torch.cat([cell_input, previous_state[:, :, :, :, :, idx]], dim=1)

            update = torch.sigmoid(self.update_gates[idx](stacked_inputs))
            reset = torch.sigmoid(self.reset_gates[idx](stacked_inputs))
            delta = torch.tanh(
                self.out_gates[idx](torch.cat([cell_input, previous_state[:, :, :, :, :, idx] * reset], dim=1))
            )
            cell_input = previous_state[:, :, :, :, :, idx] * (1 - update) + delta * update
            new_states.append(cell_input)
            cell_input = F.relu(cell_input, inplace=False)
        if len(conv_skip) > 0:
            out = self.conv_blocks[self.num_layers](torch.cat([*conv_skip[-self.dense_connect :], cell_input], dim=1))
        else:
            out = self.conv_blocks[self.num_layers](cell_input)

        return out, torch.stack(new_states, dim=-1)


class Conv2dGRU(nn.Module):
    """2D Convolutional GRU Network."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: Optional[int] = None,
        num_layers: int = 2,
        gru_kernel_size=1,
        orthogonal_initialization: bool = True,
        instance_norm: bool = True,
        dense_connect: int = 0,
        replication_padding: bool = True,
    ):
        """Inits :class:`Conv2dGRU`.

        Parameters
        ----------
        in_channels: int
            Number of input channels.
        hidden_channels: int
            Number of hidden channels.
        out_channels: Optional[int]
            Number of output channels. If None, same as in_channels. Default: None.
        num_layers: int
            Number of layers. Default: 2.
        gru_kernel_size: int
            Size of the GRU kernel. Default: 1.
        orthogonal_initialization: bool
            Orthogonal initialization is used if set to True. Default: True.
        instance_norm: bool
            Instance norm is used if set to True. Default: False.
        dense_connect: int
            Number of dense connections.
        replication_padding: bool
            If set to true replication padding is applied.
        """
        super().__init__()

        if out_channels is None:
            out_channels = in_channels

        self.num_layers = num_layers
        self.hidden_channels = hidden_channels
        self.dense_connect = dense_connect

        self.reset_gates = nn.ModuleList([])
        self.update_gates = nn.ModuleList([])
        self.out_gates = nn.ModuleList([])
        self.conv_blocks = nn.ModuleList([])

        # Create convolutional blocks
        for idx in range(num_layers + 1):
            in_ch = in_channels if idx == 0 else (1 + min(idx, dense_connect)) * hidden_channels
            out_ch = hidden_channels if idx < num_layers else out_channels
            padding = 0 if replication_padding else (2 if idx == 0 else 1)
            block: List[nn.Module] = []
            if replication_padding:
                if idx == 1:
                    block.append(nn.ReplicationPad2d(2))
                else:
                    block.append(nn.ReplicationPad2d(2 if idx == 0 else 1))
            block.append(
                nn.Conv2d(
                    in_channels=in_ch,
                    out_channels=out_ch,
                    kernel_size=5 if idx == 0 else 3,
                    dilation=(2 if idx == 1 else 1),
                    padding=padding,
                )
            )
            self.conv_blocks.append(nn.Sequential(*block))

        # Create GRU blocks
        for idx in range(num_layers):
            for gru_part in [self.reset_gates, self.update_gates, self.out_gates]:
                gru_block: List[nn.Module] = []
                if instance_norm:
                    gru_block.append(nn.InstanceNorm2d(2 * hidden_channels))
                gru_block.append(
                    nn.Conv2d(
                        in_channels=2 * hidden_channels,
                        out_channels=hidden_channels,
                        kernel_size=gru_kernel_size,
                        padding=gru_kernel_size // 2,
                    )
                )
                gru_part.append(nn.Sequential(*gru_block))

        if orthogonal_initialization:
            for reset_gate, update_gate, out_gate in zip(self.reset_gates, self.update_gates, self.out_gates):
                nn.init.orthogonal_(reset_gate[-1].weight)
                nn.init.orthogonal_(update_gate[-1].weight)
                nn.init.orthogonal_(out_gate[-1].weight)
                nn.init.constant_(reset_gate[-1].bias, -1.0)
                nn.init.constant_(update_gate[-1].bias, 0.0)
                nn.init.constant_(out_gate[-1].bias, 0.0)

    def forward(
        self,
        cell_input: torch.Tensor,
        previous_state: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Computes Conv2dGRU forward pass given tensors `cell_input` and `previous_state`.

        Parameters
        ----------
        cell_input: torch.Tensor
            Input tensor.
        previous_state: torch.Tensor
            Tensor of previous hidden state.

        Returns
        -------
        out, new_states: (torch.Tensor, torch.Tensor)
            Output and new states.
        """
        new_states: List[torch.Tensor] = []
        conv_skip: List[torch.Tensor] = []

        if previous_state is None:
            #print('no previous states found, initialize with zeros')
            batch_size, spatial_size = cell_input.size(0), (cell_input.size(2), cell_input.size(3))
            state_size = [batch_size, self.hidden_channels] + list(spatial_size) + [self.num_layers]
            previous_state = torch.zeros(*state_size, dtype=cell_input.dtype).to(cell_input.device)

        for idx in range(self.num_layers):
            if len(conv_skip) > 0:
                cell_input = F.relu(
                    self.conv_blocks[idx](torch.cat([*conv_skip[-self.dense_connect :], cell_input], dim=1)),
                    inplace=True,
                )
            else:
                cell_input = F.relu(self.conv_blocks[idx](cell_input), inplace=True)
            if self.dense_connect > 0:
                conv_skip.append(cell_input)
            
            # only take the desired hidden states
            stacked_inputs = torch.cat([cell_input, previous_state[:, :, :, :, idx]], dim=1)

            update = torch.sigmoid(self.update_gates[idx](stacked_inputs))
            #print(update)
            reset = torch.sigmoid(self.reset_gates[idx](stacked_inputs))
            delta = torch.tanh(
                self.out_gates[idx](torch.cat([cell_input, previous_state[:, :, :, :, idx] * reset], dim=1))
            )
            cell_input = previous_state[:, :, :, :, idx] * (1 - update) + delta * update
            new_states.append(cell_input)
            cell_input = F.relu(cell_input, inplace=False)
        if len(conv_skip) > 0:
            out = self.conv_blocks[self.num_layers](torch.cat([*conv_skip[-self.dense_connect :], cell_input], dim=1))
        else:
            out = self.conv_blocks[self.num_layers](cell_input)

        return out, torch.stack(new_states, dim=-1)


class RIM(nn.Module):
    r"""
    Recurrent Interaction Network (RIM) module.

    Arguments to be added.
    """
    def __init__(self,
                 ndim,
                 size,
                 init_mode='identity',
                 num_blocks = (1),
                 num_steps=6,
                 scale_step_size=True,
                 tau_config=None,
                 similarity_mode = 'likelihood', # raw: [src, tgt], #likelihood: [lklhd], #any else: [zero]
                 similarity='ssd', 
                 similarity_config=None,
                 regulariser_config=None,
                 nmi_config=None,
                 rnn_config=None,
                 loss_decay = None,
                 ):
        super(RIM, self).__init__()

        self.ndim = ndim # the dimension of data, now RIM supports both 2D and 3D inputs
        self.init_mode = init_mode
        self.num_steps = num_steps # number of inference steps in RIM
        self.num_resolutions = len(num_blocks) 
        # define similarity measure
        self.similarity = similarity
        self.similarity_mode = similarity_mode

        self.tau_config = tau_config
        # the use of tau should be considered more carefully as they are trainable...
        # instead, we need to come up with another weight list of loss
        self.similarity_config = similarity_config
        self.regulariser_config = regulariser_config
        self.nmi_config = nmi_config
        self.rnn_config = rnn_config

        # configure tau, now just give the value of 1 and untrainable...
        if scale_step_size:
            # scale the initial tau with 1/(number_or_blocks)
            step_size_scale = 1 / (num_steps + 1)
            self.tau_config.init = step_size_scale * self.tau_config.init

        # configure similarity term for RIM, which needs gradient 
        self.SIMILARITY = {'ssd': SSDSimilarity, 'ncc': NCCSimilarity, 'nmi': NMISimilarity}[similarity]
        
        # what if we change the simterm into sim blocks just like gradirn?

        # set simi larity (likelihood) module
        if similarity == 'nmi':
            self.likelihood_similarity = self.SIMILARITY(self.tau_config, self.nmi_config)
        else:
            self.likelihood_similarity = self.SIMILARITY(self.tau_config)
        
        # set RNN module
        if self.ndim == 2:
            self.RNN = RNN(**rnn_config)
        elif self.ndim == 3:
            self.RNN = RNN_3D(**rnn_config)
        else:
            raise NotImplementedError('RIM only supports 2D and 3D inputs')

        # initialise grid (or grids for future use?), as for one resolution, one grid is considered
        for lvl in range(self.num_resolutions):
            grid = self.get_norm_grid([s // 2**lvl for s in size])
            self.register_buffer(f'grid_lvl{self.num_resolutions - lvl - 1}', grid)

    @staticmethod
    def get_norm_grid(size):
        grid = torch.meshgrid([torch.linspace(-1, 1, s) for s in size])
        grid = torch.stack(grid, 0).requires_grad_(False)  # (ndims, *size)
        return grid
    
    def forward(self, tars: list, srcs: list):
        # even for one level of resolution, we still use the same format as GraDIRN
        device = tars[0].device

        # initialise displacement and hidden states
        disp = torch.zeros(tars[0].shape[0], self.ndim, *tars[0].shape[2:], device=device)
        hidden_states = [None, None]
        disps = []
        hidden_states_list = []
        likelihood_list = []

        for lvl in range(self.num_resolutions):
            for step in range(self.num_steps):
                tar, src = tars[lvl], srcs[lvl]

                # get current gradient of likelihood function
                with torch.set_grad_enabled(True):
                    disp.requires_grad_(True)
                    warped_src = warp_fn(src, disp, self.__getattr__(f'grid_lvl{lvl}'), backwards_grad= True)
                    likelihood_gradient = self.likelihood_similarity(tar, warped_src, disp)
                    likelihood_list.append(likelihood_gradient)
                # now concatenate the likelihood gradient with the displacement
                if self.similarity_mode == 'raw_explicit':
                    rim_input = torch.cat([disp, tar, warped_src], dim=1)
                elif self.similarity_mode == 'raw_implicit':
                    rim_input = torch.cat([disp, tar, src], dim=1)
                elif self.similarity_mode == 'likelihood':
                    rim_input = torch.cat([disp, likelihood_gradient], dim=1)
                elif self.similarity_mode =='zero':
                    rim_input = torch.cat([disp, torch.zeros_like(disp)], dim=1)
                else:
                    raise NotImplementedError('similarity mode not implemented')
                # RNN step
                dx, hidden_states = self.RNN(rim_input, hidden_states)

                # RNN output the displacement increment, so we need to add it to the previous displacement
                disp = disp + dx
                disps.append(disp)
                hidden_states_copy = [hidden_states[0].clone(), hidden_states[1].clone()]
                hidden_states_list.append(hidden_states_copy)
                #print(disp.shape)
        return disps, hidden_states_list, likelihood_list
    
