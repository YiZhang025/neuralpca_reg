"""
T1 Mapping配置模块
允许用户选择使用scipy或pytorch的T1 mapping方法
"""

import os
from utils.t1map import MOLLIT1mapParallel
from utils.t1map_pytorch import MOLLIT1mapPyTorch

def get_t1map_instance(method='pytorch', **kwargs):
    """
    根据配置获取T1 mapping实例
    
    Args:
        method: 'scipy' 或 'pytorch'
        **kwargs: 传递给具体实现的参数
        
    Returns:
        T1 mapping实例
    """
    if method.lower() == 'scipy':
        print("使用Scipy T1 mapping方法")
        return MOLLIT1mapParallel()
    elif method.lower() == 'pytorch':
        print("使用PyTorch T1 mapping方法")
        return MOLLIT1mapPyTorch(**kwargs)
    else:
        raise ValueError(f"不支持的T1 mapping方法: {method}")

def get_t1map_method_from_env():
    """
    从环境变量获取T1 mapping方法
    默认使用pytorch方法
    """
    method = os.environ.get('T1MAP_METHOD', 'pytorch')
    return method

def get_t1map_kwargs_from_env():
    """
    从环境变量获取T1 mapping参数
    """
    kwargs = {}
    
    # PyTorch特定参数
    if os.environ.get('T1MAP_OPTIMIZATION_STEPS'):
        kwargs['optimization_steps'] = int(os.environ.get('T1MAP_OPTIMIZATION_STEPS'))
    
    if os.environ.get('T1MAP_LEARNING_RATE'):
        kwargs['learning_rate'] = float(os.environ.get('T1MAP_LEARNING_RATE'))
    
    if os.environ.get('T1MAP_POLARITY_RECOVERY_START'):
        kwargs['polarity_recovery_start'] = int(os.environ.get('T1MAP_POLARITY_RECOVERY_START'))
    
    if os.environ.get('T1MAP_POLARITY_RECOVERY_END'):
        kwargs['polarity_recovery_end'] = int(os.environ.get('T1MAP_POLARITY_RECOVERY_END'))
    
    return kwargs 