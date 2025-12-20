import math
import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from functools import partial
from torch.optim.lr_scheduler import LambdaLR, CosineAnnealingLR, SequentialLR
from src_pscad.data.config import EXT_PAD, SKETCH_PAD



def schedule_with_warmup(optimizer, num_warmup_steps, last_epoch = -1):
    """
    Create a schedule with a constant learning rate preceded by a warmup period during which the learning rate
    increases linearly between 0 and the initial lr set in the optimizer.

    Args:
        optimizer (:class:`~torch.optim.Optimizer`):
            The optimizer for which to schedule the learning rate.
        num_warmup_steps (:obj:`int`):
            The number of steps for the warmup phase.
        last_epoch (:obj:`int`, `optional`, defaults to -1):
            The index of the last epoch when resuming training.

    Return:
        :obj:`torch.optim.lr_scheduler.LambdaLR` with the appropriate schedule.
    """

    def lr_lambda(current_step: int):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1.0, num_warmup_steps))
        return 1.0

    return LambdaLR(optimizer, lr_lambda, last_epoch=last_epoch)


def bbox_schedule_with_warmup(optimizer, warmup_iteration, milestone_iteration):
    def lr_lambda(current_step):
        # 将学习率从1e-3调整到6e-5
        if current_step > -1:
            return 6e-2
    Lambda_scheduler_1 = schedule_with_warmup(optimizer, warmup_iteration)
    Lambda_scheduler_2 = LambdaLR(optimizer, lr_lambda)
    seq_scheduler = SequentialLR(
        optimizer, [Lambda_scheduler_1, Lambda_scheduler_2], milestones=[milestone_iteration]
    )
    return seq_scheduler


def cos_schedule_with_warmup(optimizer, warmup_iteration, max_iteration):

    Lambda_sheduler = schedule_with_warmup(optimizer, warmup_iteration)
    cos_scheduler = CosineAnnealingLR(optimizer, T_max=max_iteration - warmup_iteration, eta_min=1e-6)
    Sequtial_scheduler = SequentialLR(
        optimizer, [Lambda_sheduler, cos_scheduler], milestones=[warmup_iteration]
    )
    return Sequtial_scheduler



def cos_schedule_Lambda_warmup(optimizer, warmup_iteration, max_iteration, milestone_iterations):
    def lr_lambda(current_step, milestone_step):
        # 将学习率从1e-3调整到6e-5
        if -1 < current_step < milestone_step:
            return 9e-2
        elif current_step >= milestone_step:
            return 9e-2 * 0.5 * (
                    1 + np.cos((current_step - milestone_step) / (max_iteration - milestone_step) * np.pi)
            ) + 1e-8

    Lambda_scheduler_1 = schedule_with_warmup(optimizer, warmup_iteration)

    lr_lambda_2 = partial(lr_lambda, milestone_step=milestone_iterations[1])
    Lambda_scheduler_2 = LambdaLR(optimizer, lr_lambda_2)

    seq_scheduler = SequentialLR(
        optimizer, [Lambda_scheduler_1, Lambda_scheduler_2], milestones=[milestone_iterations[0]]
    )
    return seq_scheduler



def get_custom_lr_scheduler(optimizer, total_iterations, iteration_phase1, iterations_phase2, iterations_phase3):
    # 这里的参数是乘到base_lr上的
    initial_lr = 0
    phase2_lr = 1
    phase3_lr = 9e-2
    min_lr = 5e-3

    def lr_lambda(iteration):
        if iteration <= iteration_phase1:
            return initial_lr + (phase2_lr - initial_lr) * (iteration / iteration_phase1)
        elif iteration <= iteration_phase1 + iterations_phase2:
            return phase2_lr
        elif iteration <= iteration_phase1 + iterations_phase2 + iterations_phase3:
            return phase3_lr
        else:
            return min_lr + 0.5 * (phase3_lr - min_lr) * \
                   (1 + math.cos(math.pi * (iteration - iteration_phase1 - iterations_phase2 - iterations_phase3) /
                    total_iterations))

    lr_scheduler = LambdaLR(optimizer, lr_lambda)

    return lr_scheduler



def top_k_top_p_filtering(logits, top_k=0, top_p=0.0, filter_value=-float('Inf')):
    """ Filter a distribution of logits using top-k and/or nucleus (top-p) filtering
        Args:
            logits: logits distribution shape (vocabulary size)
            top_k >0: keep only top k tokens with highest probability (top-k filtering).
            top_p >0.0: keep the top tokens with cumulative probability >= top_p (nucleus filtering).
                Nucleus filtering is described in Holtzman et al. (http://arxiv.org/abs/1904.09751)
    """
    assert logits.dim() == 1  # batch size 1 for now - could be updated for more but the code would be less clear
    top_k = min(top_k, logits.size(-1))  # Safety check
    if top_k > 0:
        # Remove all tokens with a probability less than the last token of the top-k
        indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
        logits[indices_to_remove] = filter_value

    if top_p > 0.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

        # Remove tokens with cumulative probability above the threshold
        sorted_indices_to_remove = cumulative_probs > top_p
        # Shift the indices to the right to keep also the first token above the threshold
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0

        indices_to_remove = sorted_indices[sorted_indices_to_remove]
        logits[indices_to_remove] = filter_value
    return logits



class Embedder(nn.Module):
    def __init__(self, vocab_size, d_model):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self._init_embeddings()

    def _init_embeddings(self):
        nn.init.kaiming_normal_(self.embed.weight, mode="fan_in")

    def forward(self, x):
        return self.embed(x)



class PositionalEncoding(nn.Module):

    def __init__(self, d_model, dropout=0.1, max_len=250):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        position = torch.arange(0, max_len, dtype=torch.long).unsqueeze(1)
        self.register_buffer('position', position)
        self.pos_embed = nn.Embedding(max_len, d_model)
        self._init_embeddings()

    def _init_embeddings(self):
        nn.init.kaiming_normal_(self.pos_embed.weight, mode="fan_in")

    def forward(self, x, start_token=0):
        pos = self.position[start_token: start_token + x.size(0)]
        x = x + self.pos_embed(pos)
        return self.dropout(x)



def ext_regression_loss(
    preds, gts, iter_cur, iter_step=2000,
    loss_weight_start=0.001, loss_weight_end=1.0, with_softmax=False
):
    # NOTE: 注意，ext_regression_loss中，对于坐标的回归和新的loss ext_bbos_loss有一些细节上的区别，因此两个loss
    #   不能互相替换使用，
    #   细节1：scale 的dequantize方式
    #   细节2：在第epoch_threshold个epoch之后，切换成bbox loss
    # 目前实现单步loss，因此preds和gts都是只有前八个值为坐标
    quantize_bits = 6
    def dequantize(verts, n_bits=6, min_range=-1, max_range=1):
        range_quantize = 2 ** n_bits - 1
        verts = verts.to(torch.float32)
        verts = verts * (max_range - min_range) / range_quantize + min_range
        return verts

    gts_token = gts[:, :8] - EXT_PAD
    gts_coord = dequantize(gts_token)  # 获得gt coordinates
    gts_scale = dequantize(gts_token[:, 2], min_range=-1, max_range=1)
    gts_coord[:, 2] = gts_scale

    weight = torch.arange(0, 2 ** quantize_bits, 1, device=preds.device)
    coords_weight = dequantize(weight)
    scales_weight = dequantize(weight, min_range=-1, max_range=1)
    if with_softmax:
        preds = F.softmax(preds, dim=-1)  # 不加softmax似乎更好一点
    preds_coord = preds[:, :8, EXT_PAD:].unsqueeze(-1)  # 注意：这里的权重没有做softmax，不知道加上会好吗，试试？
    total_weight = coords_weight.view(1, 1, -1).repeat(*preds_coord.shape[:2], 1).unsqueeze(-2)
    total_weight[:, 2] = scales_weight

    preds_coord = torch.einsum('bnxy, bnyz -> bnxz', total_weight, preds_coord)
    preds_coord = preds_coord.squeeze()

    coord_reg_loss = F.mse_loss(gts_coord, preds_coord, reduction='mean')

    if iter_cur > iter_step:
        loss_weight = loss_weight_end
    else:
        loss_weight = iter_cur * loss_weight_end / iter_step + loss_weight_start
    return loss_weight * coord_reg_loss



def ext_bbox_loss(
    preds, gts, rots, epoch_cur, iter_cur,
    iter_step=4000, loss_weight_start=1.0, loss_weight_end=5.0,
    epoch_reg_bbox_thres=100, loss_weight_bbox=1.0):
    """
    根据pred和gt sequence render pred 和 gt bbox, 计算IoU loss
    :param preds: (n, 11, 66)
    :param gts: (n, 11)
    :param rots: (n,4,4) invariant rotation matrix
    :param epoch_cur: 当前iter
    :param iter_step: regression loss weight逐渐增大，到iter_step的时候达到最大，之后一直保持不变;
    :param epoch_reg_bbox_thres: regression loss和 bbox loss交界
    :param loss_weight_bbox: bbox loss weight
    :return: loss item
    """
    # NOTE: 计算步骤
    #   1.像ext_regression_loss一样，利用logit weighted coord 计算法向为(0,0,1)的bbox角点(x1,y1,z1) (x2,y2,z2)
    #   2.利用gt rotation matrix将bbox转到实际位置，(x1,y1,z1)=>(x1',y1',z1')...
    #   3.计算IoU loss
    quantize_bits = 6
    EPSILON = 1e-8
    def dequantize(verts, n_bits=6, min_range=-1, max_range=1):
        range_quantize = 2 ** n_bits - 1
        verts = verts.to(torch.float32)
        verts = verts * (max_range - min_range) / range_quantize + min_range
        return verts

    def construct_bbox(tars_coord, inv_rot):
        """
        构造法向为(0, 0, 1)的bbox，并用于计算IoU，这是因为即使rotation改变bbox的尺度，也是倍增倍减，
        不会对IoU造成影响
        但是该bbox和pcd的位置并没有对上，还要再乘一个rot才能对上
        :param tars_coord: torch.tensor([n, 8])
        :param inv_rot:  torch.tensor([n,4,4])
        :return:
        """
        # 根据坐标构建发现为(0, 0, 1)的bbox
        x1, y1, z1, x2, y2, z2 = -1, -1, 0, 1, 1, 0  # -0.015, 1, 1, -0.015
        # scale
        tars_x1, tars_y1, tars_x2, tars_y2 = tars_coord[:, 2] * x1, tars_coord[:, 2] * y1, \
                                         tars_coord[:, 2] * x2, tars_coord[:, 2] * y2
        # center
        tars_x1, tars_y1, tars_x2, tars_y2 = tars_coord[:, 0] + tars_x1, tars_coord[:, 1] + tars_y1, \
                                         tars_coord[:, 0] + tars_x2, tars_coord[:, 1] + tars_y2
        tars_z1, tars_z2 = tars_coord[:, 3] + z1, tars_coord[:, 4] + z2
        padding = torch.ones_like(tars_z1).unsqueeze(1)

        pt1, pt2 = torch.cat([tars_x1.unsqueeze(1), tars_y1.unsqueeze(1), tars_z1.unsqueeze(1), padding], dim=1), \
                   torch.cat([tars_x2.unsqueeze(1), tars_y2.unsqueeze(1), tars_z2.unsqueeze(1), padding], dim=1)

        # # rotation
        # pt1, pt2 = torch.einsum('bxy, byz -> bxz', rot, pt1), torch.einsum('bxy, byz -> bxz', rot, pt2)
        # translation
        trans = tars_coord[:, 5:8]
        trans = torch.cat([trans, padding], dim=1).unsqueeze(-1) #b,4,1
        trans_standard = torch.einsum('bxy, byz -> bxz', inv_rot, trans)
        pt1, pt2 = pt1.unsqueeze(-1) + trans_standard, pt2.unsqueeze(-1) + trans_standard
        return pt1[:, :-1, :], pt2[:, :-1, :]

    def Bbox_3D_IoU(gts_pt1, gts_pt2, preds_pt1, preds_pt2):
        """
        :param gts_pt1: torch.tensor(n,3,1)
        :param gts_pt2: torch.tensor(n,3,1)
        :param preds_pt1: torch.tensor(n,3,1)
        :param preds_pt2: torch.tensor(n,3,1)
        :return:
        """
        # 是阉割版本的3D bbox loss，因为可以确定gts_pt1, preds_pt1一定是在左下角，
        # gts_pt2, preds_pt2一定是在右上角
        pt1, pt2 = torch.cat([gts_pt1, preds_pt1], dim=2), torch.cat([gts_pt2, preds_pt2], dim=2)
        max_pt1, _ = torch.max(pt1, dim=2)  # n,3
        min_pt2, _ = torch.min(pt2, dim=2)  # n,3
        inter_xyz = F.relu(min_pt2 - max_pt1)  # n,3
        inter = torch.prod(inter_xyz, dim=1) # n
        area1 = torch.prod(gts_pt2 - gts_pt1, dim=1).squeeze() # n
        area2 = torch.prod(preds_pt2 - preds_pt1, dim=1).squeeze()
        IoU = inter / (area1 + area2 - inter) + EPSILON
        return IoU

    # 获得gt coordinates
    gts_token = gts[:, :8] - EXT_PAD
    gts_coord = dequantize(gts_token)
    gts_scale = dequantize(gts_token[:, 2], min_range=0, max_range=1)
    gts_coord[:, 2] = gts_scale

    # 获得pred coordinates
    weight = torch.arange(0, 2 ** quantize_bits, 1, device=preds.device)
    coords_weight = dequantize(weight)
    scales_weight = dequantize(weight, min_range=0, max_range=1)
    preds = F.softmax(preds, dim=-1)
    preds_coord = preds[:, :8, EXT_PAD:].unsqueeze(-1)  # 注意：这里的权重没有做softmax，不知道加上会好吗，试试？
    total_weight = coords_weight.view(1, 1, -1).repeat(*preds_coord.shape[:2], 1).unsqueeze(-2)
    total_weight[:, 2] = scales_weight
    preds_coord = torch.einsum('bnxy, bnyz -> bnxz', total_weight, preds_coord)
    preds_coord = preds_coord.squeeze()

    # NOTE: debug code
    # preds_token = preds[:, :8] - EXT_PAD
    # preds_coord = dequantize(preds_token)
    # preds_scale = dequantize(preds_token[:, 2], min_range=0, max_range=1)
    # preds_coord[:, 2] = preds_scale
    coord_reg_loss = F.mse_loss(gts_coord, preds_coord, reduction='mean')
    if iter_cur > iter_step:
        loss_weight_reg = loss_weight_end
    else:
        loss_weight_reg = iter_cur * loss_weight_end / iter_step + loss_weight_start

    if epoch_cur >= epoch_reg_bbox_thres:
        # 根据gts_coord和preds_coord构建 bbox
        gts_pt1s, gts_pt2s = construct_bbox(gts_coord, rots)
        preds_pt1s, preds_pt2s = construct_bbox(preds_coord, rots)
        IoU = Bbox_3D_IoU(gts_pt1s, gts_pt2s, preds_pt1s, preds_pt2s)
        coord_bbox_loss = torch.mean(-1 * torch.log(IoU))
        return loss_weight_bbox * coord_bbox_loss # + loss_weight_reg * coord_reg_loss

    return loss_weight_reg * coord_reg_loss



def sketch_regression_loss(x_preds, y_preds, gts, iter_cur, iter_step=4000, loss_weight_start=1, loss_weight_end=10.0):
    """
    输入的是sketch的x,y token,和sketch_regression_loss_V3的区别只有这一区别
    :param x_preds: shape=b,l,c
    :param y_preds: shape=b,l,c
    :param gts: shape=b,l
    :param iter_cur: 当前iter
    :param iter_step: regression_loss的weight增长到1，需要的iter数
    :param loss_weight_start: iter=1的regression_loss weight
    :param loss_weight_end: iter= iter_step时的regression_loss weight
    :return:
    """
    N_BITS = 6
    def dequantize(verts, n_bits=6, min_range=-1, max_range=1):
        range_quantize = 2 ** n_bits - 1
        verts = verts.to(torch.float32)
        verts = verts * (max_range - min_range) / range_quantize + min_range
        return verts

    gts_coord = gts - SKETCH_PAD
    coord_mask = (gts_coord >= 0).to(torch.float32)
    gts_coord_1 = gts_coord // (2 ** N_BITS)  # y
    gts_coord_0 = gts_coord - gts_coord_1 * (2 ** N_BITS)  # x
    gts_coord_1, gts_coord_0 = dequantize(gts_coord_1.to(torch.float32)), dequantize(gts_coord_0.to(torch.float32))

    # 给不同的Index辅以不同的二维权重，二维权重分别计算损失
    # coord_1的权重dequantize
    weight = torch.arange(0, 2 ** N_BITS, 1, device=x_preds.device)
    coord_0_weight = dequantize(weight)

    x_preds, y_preds = F.softmax(x_preds, dim=-1), F.softmax(y_preds, dim=-1)  # sketch中加了softmax，ext中没有加
    x_preds, y_preds = x_preds[:, :, SKETCH_PAD:], y_preds[:, :, SKETCH_PAD:]
    preds_coord_0, preds_coord_1 = torch.einsum('bxy,y -> bx', x_preds, coord_0_weight), \
                                   torch.einsum('bxy,y -> bx', y_preds, coord_0_weight)
    coord_0_reg_loss = F.mse_loss(gts_coord_0, preds_coord_0, reduction='none') * coord_mask
    coord_1_reg_loss = F.mse_loss(gts_coord_1, preds_coord_1, reduction='none') * coord_mask

    if iter_cur >= iter_step:
        loss_weight = loss_weight_end
    else:
        loss_weight = iter_cur * loss_weight_end / iter_step + loss_weight_start

    loss_total = loss_weight * (coord_0_reg_loss + coord_1_reg_loss) / torch.sum(coord_mask)
    return torch.sum(loss_total)



def sketch_regression_loss_V3(preds, gts, iter_cur, iter_step=4000, loss_weight_start=0.0005, loss_weight_end=10.0):
    """
    输入的是 xy合起来的token, 和sketch_regression_loss的区别只有这一处
    :param preds: shape=b,l,c
    :param gts: shape=b,l
    :param iter_cur: 当前iter
    :param iter_step: regression_loss的weight增长到1，需要的iter数
    :param loss_weight_start: iter=1的regression_loss weight
    :param loss_weight_end: iter= iter_step时的regression_loss weight
    :return:
    """
    N_BITS = 6
    def dequantize(verts, n_bits=6, min_range=-1, max_range=1):
        range_quantize = 2 ** n_bits - 1
        verts = verts.to(torch.float32)
        verts = verts * (max_range - min_range) / range_quantize + min_range
        return verts

    gts_coord = gts - SKETCH_PAD
    coord_mask = (gts_coord >= 0).to(torch.float32)
    gts_coord_1 = gts_coord // (2 ** N_BITS)  # y
    gts_coord_0 = gts_coord - gts_coord_1 * (2 ** N_BITS)  # x
    gts_coord_1, gts_coord_0 = dequantize(gts_coord_1.to(torch.float32)), dequantize(gts_coord_0.to(torch.float32))

    # 给不同的Index辅以不同的二维权重，二维权重分别计算损失
    # coord_1的权重dequantize
    weight = torch.arange(0, 2 ** N_BITS, 1, device=preds.device)
    coord_1_weight = weight.unsqueeze(-1).repeat(1, 2**N_BITS).view(-1).contiguous()
    coord_0_weight = weight.unsqueeze(0).repeat(2 ** N_BITS, 1).view(-1).contiguous()
    coord_0_weight, coord_1_weight = dequantize(coord_0_weight), dequantize(coord_1_weight)

    preds = F.softmax(preds, dim=-1)
    preds = preds[:, :, SKETCH_PAD:]
    preds_coord_0, preds_coord_1 = torch.einsum('bxy,y -> bx', preds, coord_0_weight), \
                                   torch.einsum('bxy,y -> bx', preds, coord_1_weight)
    coord_0_reg_loss = F.mse_loss(gts_coord_0, preds_coord_0, reduction='none') * coord_mask
    coord_1_reg_loss = F.mse_loss(gts_coord_1, preds_coord_1, reduction='none') * coord_mask

    if iter_cur >= iter_step:
        loss_weight = loss_weight_end
    else:
        loss_weight = iter_cur * loss_weight_end / iter_step + loss_weight_start

    loss_total = loss_weight * (coord_0_reg_loss + coord_1_reg_loss) / torch.sum(coord_mask)
    return torch.sum(loss_total)



if __name__ == "__main__":
    pass