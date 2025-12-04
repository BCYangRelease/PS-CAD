
import numpy as np
import torch
from dataloader.config import *



def get_extrude_latent_pcd_mask(retain_mask):
    '''
    :param retain_mask: torch.tensor(b,g), 通过pcd 网络获取的retain cluster mask, retain的部分为1, 重叠的部分为0
    :return:
    '''
    b, g = retain_mask.shape
    mask_token = torch.any(retain_mask, dim=1)
    return ~retain_mask, mask_token



def get_sketch_latent_pcd_mask(t_center, ext, retain_mask):
    """
    :param t_center: 经过预测的ext param变换后的pcd center
    :param ext: 预测的ext sequence
    :param retain_mask: torch.tensor(b,g), 通过pcd 网络获取的retain cluster mask, retain的部分为1, 重叠的部分为0
    :return:
    """
    N_BITS = 6
    def dequantize(verts, n_bits=6, min_range=-1, max_range=1):
        range_quantize = 2 ** n_bits - 1
        verts = verts.to(torch.float32)
        verts = verts * (max_range - min_range) / range_quantize + min_range
        return verts

    slack_var = torch.tensor([29, 33], device=t_center.device)
    slack_var = dequantize(slack_var, N_BITS)
    bbox_xy_var = torch.tensor([-1, 1], dtype=torch.float32, device=t_center.device)
    bbox_xy_var = bbox_xy_var + slack_var  # 1,2
    """
    使用ext param对latent pcd进行mask，属于当前ext bbox之外的结果全部舍弃
    :param t_center: 变换后的点云，可以用pcd_enc.reforward返回的coord结果
    :param ext: 当前步骤的extrude param,需要获取其中的extrude value
    :return: latent_pcd_mask,将不属于当前extrude bbox的center点全部mask住
    """
    b, g, _ = t_center.shape
    bbox_xy_var = bbox_xy_var[None, :, None].repeat(b, 1, 1)
    if len(ext.shape) == 1:
        ext = ext[np.newaxis, :]
        ext = torch.from_numpy(ext).to(t_center.device)
    ext_value = dequantize(ext[:, 3:5] - EXT_PAD, n_bits=N_BITS)  # b,2
    ext_value = ext_value + slack_var.unsqueeze(0)
    ext_value = ext_value.unsqueeze(-1)
    # bbox 的z轴和训练时不同，训练时要尽可能的多包含一些几何上下文，提升模型的鲁棒性，加强prompt和几何上下文的关联；
    # 测试时可以用extrude对 range对点云进行一次粗糙的筛选；
    bbox_ur = torch.cat([bbox_xy_var[:, 1], bbox_xy_var[:, 1], ext_value[:, 1]], dim=-1).unsqueeze(1)  # b,1,3
    bbox_dl = torch.cat([bbox_xy_var[:, 0], bbox_xy_var[:, 0], ext_value[:, 0]], dim=-1).unsqueeze(1)

    less_ur = torch.where(t_center < bbox_ur, True, False)
    greater_dl = torch.where(t_center > bbox_dl, True, False)
    in_bbox = torch.logical_and(less_ur, greater_dl)  # b,g,3
    in_bbox = torch.all(in_bbox, dim=2)  # b,g, true为in_bbox, false为out of bbox

    cur_mask = torch.logical_and(in_bbox, retain_mask)  # 为了鲁棒性，尽量保留更多的点;
    # 对in_bbox中全部为False的mask转置
    mask_token = torch.any(cur_mask, dim=1)  # b,in_bbox全部为false时，mask_token对应的batch为false

    # 对于cur_mask (b, g), retain center为True, mask掉的为False, 因此返回时取反
    # 对于mask_token (b), 存在retaine的batch为True, 不存在retain的batch为False
    return ~cur_mask, mask_token



def get_sketch_latent_pcd_mask_v2(t_center, ext_height, retain_mask):
    """
    和get_sketch_latent_pcd_mask()的逻辑一致，区别在于输入的参数；
    :param t_center:
    :param ext_height:相比于完整的ext sequence，这里输入dequantize之后的extrude height，可以直接应用于构建
        bbox;
    :param retain_mask:
    :return:
    """
    N_BITS = 6
    def dequantize(verts, n_bits=6, min_range=-1, max_range=1):
        range_quantize = 2 ** n_bits - 1
        verts = verts.to(torch.float32)
        verts = verts * (max_range - min_range) / range_quantize + min_range
        return verts
    slack_var = torch.tensor([29, 33], device=t_center.device)
    slack_var = dequantize(slack_var, N_BITS)
    bbox_xy_var = torch.tensor([-1, 1], dtype=torch.float32, device=t_center.device)
    bbox_xy_var = bbox_xy_var + slack_var  # 1,2
    b, g, _ = t_center.shape
    bbox_xy_var = bbox_xy_var[None, :, None].repeat(b, 1, 1)

    ext_value = torch.from_numpy(ext_height).to(t_center.device)
    if len(ext_value.shape) == 1:
        # 只有一个extrude sequence
        ext_value = ext_value + slack_var
        ext_value = ext_value[None, :, None]
    elif len(ext_value.shape) == 2:
        # 多个extrude sequence同时处理
        ext_value = ext_value + slack_var[None, :]
        ext_value = ext_value[..., None]

    # bbox 的z轴和训练时不同，训练时要尽可能的多包含一些几何上下文，提升模型的鲁棒性，加强prompt和几何上下文的关联；
    # 测试时可以用extrude对 range对点云进行一次粗糙的筛选；  + 10.  - 10.
    bbox_ur = torch.cat([bbox_xy_var[:, 1], bbox_xy_var[:, 1], ext_value[:, 1] + 10.], dim=-1).unsqueeze(1)  # b,1,3
    bbox_dl = torch.cat([bbox_xy_var[:, 0], bbox_xy_var[:, 0], ext_value[:, 0] - 10.], dim=-1).unsqueeze(1)

    less_ur = torch.where(t_center < bbox_ur, True, False)
    greater_dl = torch.where(t_center > bbox_dl, True, False)
    in_bbox = torch.logical_and(less_ur, greater_dl)  # b,g,3
    in_bbox = torch.all(in_bbox, dim=2)  # b,g, true为in_bbox, false为out of bbox

    cur_mask = torch.logical_and(in_bbox, retain_mask)  # 为了鲁棒性，尽量保留更多的点;
    # 对in_bbox中全部为False的mask转置
    mask_token = torch.any(cur_mask, dim=1)  # b,in_bbox全部为false时，mask_token对应的batch为false

    # 对于cur_mask (b, g), retain center为True, mask掉的为False, 因此返回时取反
    # 对于mask_token (b), 存在retaine的batch为True, 不存在retain的batch为False
    return ~cur_mask, mask_token



# 本代码目标是用于inference时，调整数据集输出，使其能够正常的将extrude, sketch送入到render之中
def ChangeExtBoolean_1(ext):
    """将ext的倒数第二位改成union operation (token=3) """
    if isinstance(ext, torch.Tensor):
        # 要求tensor的shape必须有batch_size, 并且只有单步结果
        ext[:, 9] = 3
        return ext
    elif isinstance(ext, np.ndarray):
        # tensor的shape是一维的，单步结果
        ext[9] = 3
        return ext
    else:
        raise NotImplementedError