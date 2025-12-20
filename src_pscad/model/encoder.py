import sys
import os
os.environ["CUDA_HOME"] = "/usr/local/cuda-11.7"
sys.path.append('./')
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from torch.utils.cpp_extension import CUDA_HOME
from knn_cuda import KNN
from timm.models.layers import DropPath, trunc_normal_
from src_pscad.model.pretrain_utils.misc import fps
from src_pscad.model.pretrain_utils.config import cfg_from_yaml_file
from src_pscad.model.pretrain_utils.checkpoint import get_missing_parameters_message, get_unexpected_parameters_message
from src_pscad.model.pretrain_utils.logger import print_log



class Encoder(nn.Module):
    ## Point patch Embedding module
    def __init__(self, encoder_channel):
        super().__init__()
        self.encoder_channel = encoder_channel
        self.first_conv = nn.Sequential(
            nn.Conv1d(3, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 256, 1)
        )
        self.second_conv = nn.Sequential(
            nn.Conv1d(512, 512, 1),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Conv1d(512, self.encoder_channel, 1)
        )

    def forward(self, point_groups):
        '''
            point_groups : B G N 3
            -----------------
            feature_global : B G C
        '''
        bs, g, n, _ = point_groups.shape
        point_groups = point_groups.reshape(bs * g, n, 3)
        # encoder
        feature = self.first_conv(point_groups.transpose(2, 1))  # BG 256 n
        feature_global = torch.max(feature, dim=2, keepdim=True)[0]  # BG 256 1
        feature = torch.cat([feature_global.expand(-1, -1, n), feature], dim=1)  # BG 512 n
        feature = self.second_conv(feature)  # BG 1024 n
        feature_global = torch.max(feature, dim=2, keepdim=False)[0]  # BG 1024
        return feature_global.reshape(bs, g, self.encoder_channel)



class Group(nn.Module):
    # FPS + KNN; Or random point sampling (Truly used)
    NUM_RPS_GROUP = 256
    def __init__(self, num_group, group_size, FPS=True, PCDPROP=False):
        super().__init__()
        self.num_group = num_group
        self.group_size = group_size
        self.knn = KNN(k=self.group_size, transpose_mode=True)
        self.FPS_Token = FPS # 是否使用最远点采样
        if not self.FPS_Token:
            assert num_group >= self.NUM_RPS_GROUP, \
                'in random point sampling paradigm, the number of sampled ' \
                'center should be greater than {}'.format(self.NUM_RPS_GROUP)
        self.PCD_Property = PCDPROP

    def forward(self, xyz):
        '''
            input: B N 3
            ---------------------------
            output: B G M 3
            center : B G 3
        '''
        batch_size, num_points, _ = xyz.shape
        xyz_coord = xyz[..., :3].contiguous()
        # fps the centers out
        if self.FPS_Token:
            center = fps(xyz_coord, self.num_group)  # B G 3
        else:
            index_1 = np.random.choice(a=num_points, size=self.num_group * batch_size, replace=True)
            index_2 = np.arange(batch_size) * num_points
            index_2 = index_2[:, np.newaxis].repeat(self.num_group, axis=1).reshape(-1)
            index_center = torch.from_numpy(index_1 + index_2).to(torch.long).to(xyz.device)
            temp_xyz = xyz.view(batch_size * num_points, -1)
            center = torch.index_select(temp_xyz, dim=0, index=index_center)
            center = center.view(batch_size, self.num_group, -1)
            center = center[..., :3].contiguous()

        # knn to get the neighborhood
        _, idx = self.knn(xyz_coord, center)
        assert idx.size(1) == self.num_group
        assert idx.size(2) == self.group_size
        idx_base = torch.arange(0, batch_size, device=xyz.device).view(-1, 1, 1) * num_points
        idx = idx + idx_base
        idx = idx.view(-1)
        neighborhood = xyz.view(batch_size * num_points, -1)[idx, :]

        if self.PCD_Property:
            # 使用前三个维度的xyz coord
            neighborhood = neighborhood.view(batch_size, self.num_group, self.group_size, -1).contiguous()
            prop_size = neighborhood.shape[-1] - 3
            splits = torch.split(neighborhood, split_size_or_sections=[3, prop_size], dim=-1)
            neighbor_coord, neighbor_prop = splits[0], splits[1]
            neighbor_coord = neighbor_coord - center.unsqueeze(2)
            return torch.cat([neighbor_coord, neighbor_prop], dim=-1), center
        else:
            neighborhood = neighborhood.view(batch_size, self.num_group, self.group_size, 3).contiguous()
            # normalize
            neighborhood = neighborhood - center.unsqueeze(2)
            return neighborhood, center



## Transformers
class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x



class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
        self.scale = qk_scale or head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, mask=None):
        # mask: shape=(B*head, length,length) or (length,length)
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple), shape=(B,head,length,C//head)

        attn = (q @ k.transpose(-2, -1)) * self.scale

        if mask is not None:
            if mask.dim() == 2:     mask = mask[None, None, ...]
            elif mask.dim() == 3:   mask = mask.unsqueeze(1).expand(B, self.num_heads, N, N)
            else:
                raise NotImplementedError('attn_mask dimension not satisfied.')
            attn += mask

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x



class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)

        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)

    def forward(self, x, mask=None):
        x = x + self.drop_path(self.attn(self.norm1(x), mask=mask))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x



class TransformerEncoder(nn.Module):
    def __init__(self, embed_dim=768, depth=4, num_heads=12, mlp_ratio=4., qkv_bias=False, qk_scale=None,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.):
        super().__init__()

        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate,
                drop_path=drop_path_rate[i] if isinstance(drop_path_rate, list) else drop_path_rate
            )
            for i in range(depth)])

    def forward(self, x, pos, attn_mask=None):
        for _, block in enumerate(self.blocks):
            x = block(x + pos, mask=attn_mask)
        return x



class TransformerDecoder(nn.Module):
    # 自行实现的网络层，放置在Point-MAE编码器之后，主要目的是pcd_full与pcd_prev的特征交互；
    # 这样实现是考虑到在Point-MAE编码上进行特征交互，耗费大量的显存;
    def __init__(self, embed_dim=384, depth=4, num_heads=6, mlp_ratio=4., qkv_bias=False, qk_scale=None,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1, norm_layer=nn.LayerNorm):
        super().__init__()
        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate,
                drop_path=drop_path_rate[i] if isinstance(drop_path_rate, list) else drop_path_rate
            )
            for i in range(depth)])
        self.norm = norm_layer(embed_dim)
        self.head = nn.Identity()

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x, pos, return_token_num, return_intermediate=False, attn_mask=None):
        intermediate = []
        for _, block in enumerate(self.blocks):
            x = block(x + pos, mask=attn_mask)
            intermediate.append(x)

        x = self.head(self.norm(x[:, -return_token_num:]))  # only return the mask tokens predict pixel
        intermediate.append(x)
        if return_intermediate:
            return intermediate
        else:
            return x




class PointTransformer(nn.Module):
    # 从Point-MAE拷贝的原装模型;
    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config

        self.trans_dim = config.trans_dim
        self.depth = config.depth
        self.drop_path_rate = config.drop_path_rate
        self.cls_dim = config.cls_dim
        self.num_heads = config.num_heads

        self.group_size = config.group_size
        self.num_group = config.num_group
        self.encoder_dims = config.encoder_dims

        if kwargs.__contains__('FPS'):
            self.group_divider = Group(
                num_group=self.num_group, group_size=self.group_size, FPS=kwargs['FPS'])
        else:
            self.group_divider = Group(num_group=self.num_group, group_size=self.group_size)

        self.encoder = Encoder(encoder_channel=self.encoder_dims)

        self.pos_embed = nn.Sequential(
            nn.Linear(3, 128),
            nn.GELU(),
            nn.Linear(128, self.trans_dim)
        )

        dpr = [x.item() for x in torch.linspace(0, self.drop_path_rate, self.depth)]
        self.blocks = TransformerEncoder(
            embed_dim=self.trans_dim,
            depth=self.depth,
            drop_path_rate=dpr,
            num_heads=self.num_heads,
        )

        self.norm = nn.LayerNorm(self.trans_dim)
        self.build_loss_func()

    def build_loss_func(self):
        self.loss_ce = nn.CrossEntropyLoss()

    def get_loss_acc(self, ret, gt):
        loss = self.loss_ce(ret, gt.long())
        pred = ret.argmax(-1)
        acc = (pred == gt).sum() / float(gt.size(0))
        return loss, acc * 100

    def load_model_from_ckpt(self, bert_ckpt_path):
        if bert_ckpt_path is not None:
            ckpt = torch.load(bert_ckpt_path)
            base_ckpt = {k.replace("module.", ""): v for k, v in ckpt['base_model'].items()}

            for k in list(base_ckpt.keys()):
                if k.startswith('MAE_encoder') :
                    base_ckpt[k[len('MAE_encoder.'):]] = base_ckpt[k]
                    del base_ckpt[k]
                elif k.startswith('base_model'):
                    base_ckpt[k[len('base_model.'):]] = base_ckpt[k]
                    del base_ckpt[k]

            incompatible = self.load_state_dict(base_ckpt, strict=False)

            if incompatible.missing_keys:
                print_log('missing_keys', logger='Transformer')
                print_log(
                    get_missing_parameters_message(incompatible.missing_keys),
                    logger='Transformer'
                )
            if incompatible.unexpected_keys:
                print_log('unexpected_keys', logger='Transformer')
                print_log(
                    get_unexpected_parameters_message(incompatible.unexpected_keys),
                    logger='Transformer'
                )

            print_log(f'[Transformer] Successful Loading the ckpt from {bert_ckpt_path}', logger='Transformer')
        else:
            print_log('Training from scratch!!!', logger='Transformer')
            self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv1d):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def freeze_weights(self):
        for param in self.parameters():
            param.requires_grad = False

    def finetune_last_layer(self, layer_num=2):
        for name, param in self.named_parameters():
            if name.startswith('blocks'):
                if int(name.split('.')[2]) >= self.depth - layer_num:
                    param.requires_grad = True
                else:
                    param.requires_grad = False
            elif name.startswith('norm'):
                param.requires_grad = True
            else:
                param.requires_grad = False

    def forward(self, pts, out_add_pos=False, final_norm=True):
        if len(pts.shape) == 4:
            splits = torch.split(pts, [1, self.config.group_size], dim=2)
            center, neighborhood = splits[0].squeeze(2), splits[1]
        else:
            neighborhood, center = self.group_divider(pts)
        group_input_tokens = self.encoder(neighborhood)  # B G N

        pos = self.pos_embed(center)
        x = group_input_tokens
        # transformer
        x = self.blocks(x, pos)
        if final_norm:
            x = self.norm(x)
        if out_add_pos:
            return x + pos, neighborhood, center
        else:
            return x, neighborhood, center

    def re_pos_embed(self, pts, inv_rot, inv_trn, inv_cen, inv_scl, return_cen=False):
        # 自行实现的方法，对外部的pcd进行positional encoding的提取;
        pcd_pad = torch.ones([*pts.shape[:-1], 1], dtype=torch.float32, device=pts.device)
        pts_ = torch.cat([pts, pcd_pad], dim=-1).unsqueeze(-1)  # b,n_plane,n_point,4,1
        pts_ = torch.einsum('bxy,bnmyz->bnmxz', inv_trn, pts_)
        pts_ = torch.einsum('bxy,bnmyz->bnmxz', inv_rot, pts_)
        pts_ = torch.einsum('bxy,bnmyz->bnmxz', inv_cen, pts_)
        pts_ = torch.einsum('bxy,bnmyz->bnmxz', inv_scl, pts_)
        pts_ = pts_.squeeze(-1)[..., :3].contiguous()  # b,n_plane,n_point,3
        pos = self.pos_embed(pts_)
        if return_cen:
            return pos, pts_
        else:
            return pos



class PointTransformerPretrained_3(PointTransformer):
    # NOTE: PS-CAD点云网络;
    #   该类用于point cloud segmentation
    #   继承类用于extrude/sketch/boolean operation 预测时的点云编码
    def __init__(self, config=None, **kwargs):
        if config is None:
            config = cfg_from_yaml_file('src_pscad//model/encoder_config.yaml')
        super().__init__(config.model, **kwargs)
        self.decoder_depth = config.model.decoder_depth
        self.decoder_num_heads = config.model.decoder_num_heads
        dpr = [x.item() for x in torch.linspace(0, self.drop_path_rate, self.decoder_depth)]
        self.MAE_decoder = TransformerDecoder(
            embed_dim=self.trans_dim,
            depth=self.decoder_depth,
            drop_path_rate=dpr,
            num_heads=self.decoder_num_heads,
        )
        self.head = nn.Linear(self.trans_dim, 2)  # 给出label，判断该cluster是否保留，用于后续的重建
        if kwargs.__contains__('task_mode'):
            self.task_mode = kwargs['task_mode']
        else:
            self.task_mode = 'sub'  # 默认只训练MAE_deocder，用于生成point cloud segmentation的feat mask


    def finetune_last_layer(self, layer_num=2):
        for name, param in self.named_parameters():
            if name.startswith('blocks'):
                if int(name.split('.')[2]) >= self.depth - layer_num:
                    param.requires_grad = True
                else:
                    param.requires_grad = False
            elif name.startswith('norm'):
                param.requires_grad = True
            elif name.startswith('MAE_decoder'):
                param.requires_grad = True
            elif name.startswith('head'):
                param.requires_grad = True
            else:
                param.requires_grad = False


    def forward(self, pcd_full, pcd_prev, out_add_pos=False):
        feat_full, neighborhood_f, center_f = super().forward(pcd_full, out_add_pos=False, final_norm=False)
        feat_prev, neighborhood_p, center_p = super().forward(pcd_prev, out_add_pos=False, final_norm=False)
        pos_f, pos_p = self.pos_embed(center_f), self.pos_embed(center_p)
        feat, pos = torch.cat([feat_full, feat_prev], dim=1), torch.cat([pos_f, pos_p], dim=1)

        # F.sigmoid(logits)
        if self.task_mode == 'sub':
            dec_out = self.MAE_decoder(feat, pos, feat.shape[1])
            logits = self.head(dec_out).transpose(1, 2)  # b,n,self.trans_dim => b,n,2
            return logits
        elif self.task_mode == 'main':
            dec_out = self.MAE_decoder(feat, pos, feat.shape[1], return_intermediate=True)
            logits = self.head(dec_out[-1]).transpose(1, 2)  # b,n,self.trans_dim => b,n,2
            # nei, cen = torch.cat([neighborhood_f, neighborhood_p], dim=1), torch.cat([center_f, center_p], dim=1)
            with torch.no_grad():
                prob = F.softmax(logits, dim=1)
                mask = torch.argmax(prob, dim=1).to(torch.bool)  # b,n
            return prob, mask, neighborhood_f, neighborhood_p, center_f, center_p
            # feat_out = self.norm(dec_out[-3])  # -3 是倒数第二个blocks的输出
            # if out_add_pos:
            #     return feat_out + pos, nei, cen, logits, mask
            # else:
            #     return feat_out, nei, cen, logits, mask
        else:
            raise NotImplementedError



class PointTransformerPretrained_32(PointTransformerPretrained_3):
    # 用于sketch/extrude operation预测的点云编码器;
    # forward核心流程:
    #   1.根据pcd_ref mask，分别在pcd_full, pcd_prev上进行masked Point-MAE，提取feat_full, feat_prev (Mask_encode方法)
    #   2.根据pcd_ref_mask，在自行实现的Transformer上，进行feat_full, feat_prev之间的masked特征交互 (Mask_decode方法)
    # infer/infer_batch核心流程类似，为了运行方便，实现上有少许细节不同

    def MAE_encode(self, pts, retain_mask, out_add_pos=False, final_norm=True):
        B, N = retain_mask.shape
        M = torch.where(retain_mask == 0, 0., float('-inf'))
        attn_mask = M[:, None, :].repeat(1, N, 1)  # 每一个query只能关注到没有被mask的部分;

        if len(pts.shape) == 4:
            splits = torch.split(pts, [1, self.config.group_size], dim=2)
            center, neighborhood = splits[0].squeeze(2), splits[1]
        else:
            neighborhood, center = self.group_divider(pts)
        group_input_tokens = self.encoder(neighborhood)  # B G N

        pos = self.pos_embed(center)
        x = group_input_tokens
        # transformer
        x = self.blocks(x, pos, attn_mask=attn_mask)
        if final_norm:
            x = self.norm(x)
        if out_add_pos:
            return x + pos, neighborhood, center
        else:
            return x, neighborhood, center


    def MAE_decode(self, feat_enc, pos_enc, retain_mask, first_step_token, out_add_pos=False):
        """
        feat_full和feat_prev的特征交互（feat_enc是feat_full和feat_prev的拼接）；某些情况下（如第一步重建）不需要特征交互；
        :param feat_enc:
        :param pos_enc:
        :param retain_mask:
        :param first_step_token:
        :param out_add_pos:
        :return:
        """
        # first_step_token: 是否不需要MAE_decode。
        # retain_mask: B,N，被保留下来的feat赋0， 否则为1
        B, N = retain_mask.shape
        M = torch.where(retain_mask == 0, 0., float('-inf'))
        attn_mask = M[:, None, :].repeat(1, N, 1)  # 每一个query只能关注到没有被mask的部分;

        feat_retain = self.MAE_decoder(
            feat_enc, pos_enc, feat_enc.shape[1], attn_mask=attn_mask, return_intermediate=False
        )
        first_step_token = first_step_token.unsqueeze(-1)  # b,1,1
        not_fstep_token = (~first_step_token).to(torch.float32)
        first_step_token = first_step_token.to(torch.float32)
        feat_out = self.norm(feat_enc) * first_step_token + feat_retain * not_fstep_token

        if out_add_pos:
            return feat_out + pos_enc
        else:
            return feat_out


    def forward(self, pcd_full, pcd_prev, first_step_token, retain_mask, out_add_pos=False):
        # retain_mask: 表示pcd_full, pcd_prev中pcd_ref的那部分，属于pcd_ref的标为0，否则标为1
        b, g = retain_mask.shape
        retain_mask_full, retain_mask_prev = retain_mask[:, :(g//2)], retain_mask[:, (g//2):]
        # 如果first step==1，是第一步，则retain_mask_prev全部置为0, 如果first step==0，不是第一步，则retain_mask_prev不变化
        inverse_flag = (~first_step_token).expand(b, (g//2))
        retain_mask_prev = torch.logical_and(retain_mask_prev.to(torch.bool), inverse_flag).to(torch.float32)
        feat_full, neighborhood_f, center_f = self.MAE_encode(
            pcd_full, retain_mask_full, out_add_pos=False, final_norm=False)
        feat_prev, neighborhood_p, center_p = self.MAE_encode(
            pcd_prev, retain_mask_prev, out_add_pos=False, final_norm=False)

        pos_f, pos_p = self.pos_embed(center_f), self.pos_embed(center_p)
        feat, pos = torch.cat([feat_full, feat_prev], dim=1), torch.cat([pos_f, pos_p], dim=1)

        feat_out = self.MAE_decode(feat, pos, retain_mask, first_step_token, out_add_pos=True)
        return feat_out


    def infer(self, pcd_full, pcd_prev, first_step_token, retain_mask, out_add_pos=False):
        # 在推理阶段调用的API,和forward不同之处在于，retain_mask_full / prev全部为1时，给feat_full, feat_prev赋0值
        b, g = retain_mask.shape
        retain_mask_full, retain_mask_prev = retain_mask[:, :(g//2)], retain_mask[:, (g//2):]

        # NOTE:这个逻辑不在需要，因为单独判断了retain_mask_full, retain_mask_prev是否进行MAE_encode
        # 如果first step==1，是第一步，则retain_mask_prev全部置为0, 如果first step==0，不是第一步，则retain_mask_prev不变化
        # inverse_flag = (~first_step_token).expand(b, (g//2))
        # retain_mask_prev = torch.logical_and(retain_mask_prev.to(torch.bool), inverse_flag).to(torch.float32)

        MAE_decode_flag = 1
        if torch.all(retain_mask_full, dim=1):
            MAE_decode_flag = 0
            feat_full = torch.zeros([b, g//2, self.trans_dim], dtype=torch.float32, device=pcd_full.device)
            if len(pcd_full.shape) == 4:
                splits = torch.split(pcd_full, [1, self.config.group_size], dim=2)
                center_f, neighborhood_f = splits[0].squeeze(2), splits[1]
            else:
                neighborhood_f, center_f = self.group_divider(pcd_full)
        else:
            feat_full, neighborhood_f, center_f = self.MAE_encode(
                pcd_full, retain_mask_full, out_add_pos=False, final_norm=False)

        if torch.all(retain_mask_prev, dim=1):
            MAE_decode_flag = 0
            feat_prev = torch.zeros([b, g//2, self.trans_dim], dtype=torch.float32, device=pcd_full.device)
            if len(pcd_prev.shape) == 4:
                splits = torch.split(pcd_prev, [1, self.config.group_size], dim=2)
                center_p, neighborhood_p = splits[0].squeeze(2), splits[1]
            else:
                neighborhood_p, center_p = self.group_divider(pcd_prev)
        else:
            feat_prev, neighborhood_p, center_p = self.MAE_encode(
                pcd_prev, retain_mask_prev, out_add_pos=False, final_norm=False)

        pos_f, pos_p = self.pos_embed(center_f), self.pos_embed(center_p)
        feat, pos = torch.cat([feat_full, feat_prev], dim=1), torch.cat([pos_f, pos_p], dim=1)

        MAE_decode_flag = torch.tensor(
            [[MAE_decode_flag]], device=feat.device, dtype=torch.bool).repeat(feat.shape[0], 1)
        feat_out = self.MAE_decode(feat, pos, retain_mask, ~MAE_decode_flag, out_add_pos=out_add_pos)
        return feat_out


    def infer_batch(self, pcd_full, pcd_prev, first_step_token, retain_mask, out_add_pos=False):
        # 相比于infer，本代码使用batch > 1的数据，需要针对性的调整
        # 在推理阶段调用的API,和forward不同之处在于，retain_mask_full / prev全部为1时，给feat_full, feat_prev赋随机值
        b, g = retain_mask.shape
        retain_mask_full, retain_mask_prev = retain_mask[:, :(g//2)], retain_mask[:, (g//2):]

        # 这一步不再需要了，理由见infer()
        # 如果first step==1，是第一步，则retain_mask_prev全部置为0, 如果first step==0，不是第一步，则retain_mask_prev不变化
        # inverse_flag = (~first_step_token).expand(b, (g//2))
        # retain_mask_prev = torch.logical_and(retain_mask_prev.to(torch.bool), inverse_flag).to(torch.float32)

        def process_batch_feature(mask_, pcd_):
            full_encode_flag = ~torch.all(mask_, dim=1)
            full_encode_index = torch.arange(0, b, 1).to(pcd_.device)[full_encode_flag]
            pcd_en, retain_full_en = pcd_[full_encode_flag], mask_[full_encode_flag]
            feat_en, neighborhood_en, center_en = \
                self.MAE_encode(pcd_en, retain_full_en, out_add_pos=False, final_norm=False)
            full_encode_index = full_encode_index[:, None, None]
            if len(pcd_.shape) == 4:
                splits = torch.split(pcd_, [1, self.config.group_size], dim=2)
                center_, neighborhood_ = splits[0].squeeze(2), splits[1]
            else:
                neighborhood_, center_ = self.group_divider(pcd_)
            # TODO: 将center_f和center_f_en合并起来，用torch.scatter做一个完成的feature；
            if torch.all(full_encode_flag):
                feat_, center_ = feat_en, center_en
            else:
                center_.scatter_(dim=0, index=full_encode_index.expand(-1, *center_en.shape[1:]), src=center_en)
                feat_ = torch.zeros([b, *feat_en.shape[1:]], dtype=torch.float32, device=feat_en.device)
                feat_.scatter_(dim=0, index=full_encode_index.expand(-1, *feat_en.shape[1:]), src=feat_en)
            return feat_, center_, full_encode_flag

        feat_f, center_f, encode_flag_f = process_batch_feature(retain_mask_full, pcd_full)  # b//2,n,c; b//2,n,3; b//2
        feat_p, center_p, encode_flag_p = process_batch_feature(retain_mask_prev, pcd_prev)
        decode_flag = torch.logical_and(encode_flag_f, encode_flag_p)[:, None]  #b//2,1
        pos_f, pos_p = self.pos_embed(center_f), self.pos_embed(center_p)
        feat, pos = torch.cat([feat_f, feat_p], dim=1), torch.cat([pos_f, pos_p], dim=1)
        feat_out = self.MAE_decode(feat, pos, retain_mask, ~decode_flag, out_add_pos=out_add_pos)
        return feat_out



class PointTransformerPretrained_31(PointTransformerPretrained_3):
    # 该模型用来预测Boolean operation (add = true, subtraction = False)
    def __init__(self, config=None, **kwargs):
        super().__init__(config, **kwargs)
        self.head = nn.Linear(self.trans_dim, 3)  # 有三种操作序列,intersection不一定存在数据，以防万一，给一个channel
        assert self.task_mode == 'sub', 'Boolean predictor can only use "sub" mode.'

    def forward(self, pcd_full, pcd_prev, out_add_pos=False):
        feat_full, neighborhood_f, center_f = \
            super(PointTransformerPretrained_3, self).forward(pcd_full, out_add_pos=False, final_norm=False)
        feat_prev, neighborhood_p, center_p = \
            super(PointTransformerPretrained_3, self).forward(pcd_prev, out_add_pos=False, final_norm=False)
        pos_f, pos_p = self.pos_embed(center_f), self.pos_embed(center_p)
        feat, pos = torch.cat([feat_full, feat_prev], dim=1), torch.cat([pos_f, pos_p], dim=1)
        dec_out = self.MAE_decoder(feat, pos, feat.shape[1]) # b,n,trans_dim

        dec_global_out = torch.mean(dec_out, dim=1, keepdim=True)  # b,1,trans_dim
        logits = self.head(dec_global_out).transpose(1, 2)  # b,1,self.trans_dim => b,1,3 => b,3,1
        if self.task_mode == 'sub':
            return logits
        else:
            raise NotImplementedError



if __name__ == "__main__":
    pcd_enc = PointTransformerPretrained_32()
    pcd_enc.finetune_last_layer(layer_num=3)
    params = list(filter(lambda x: x[1].requires_grad, pcd_enc.named_parameters()))
    # names = [name for name, param in pcd_enc.named_parameters()]
    pcd_enc = pcd_enc.cuda()
    while True:
        temp = torch.rand(size=(1024, 4096, 3), dtype=torch.float32).cuda()


    # neighborhood, center = pcd_enc.group_divider(temp)
    # print()


