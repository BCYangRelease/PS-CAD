# NOTE: DEPRECATED
#     """
#     2023-07-14
#     目标: 模范Zone graph的方式，搭建一个ranking network。
#     方案1: 基于纯几何的训练，输入final output， present output, next step output，输出next step
#     output的分数。
#     + 好处: 纯几何，更加熟悉;
#     + 坏处: 不能确定是否达到理想效果;
#     方案2: 基于几何 + 文本的训练，输入final output, present cmd, next step cmd，输出next step
#     cmd的分数。
#     + 好处: 可以和generator结合起来，做成一个联合优化的模型（借用GAN的技术）
#     + 坏处: 风险太大，不确定能否达到理想效果;
#     首先实现方案1:
#     + 既然是纯几何的训练，可以完全借用Zone graph的ranking network设计思路，只不过把输入的模态从zone graph
#     变成点云即可。
#     + Zone graph的输入: target shape (T); present shape (C); next step (X) + operation type;
#     + Zone graph的输出: step probability
#     + Zone graph的训练方式: 在众多可能的下一步operation中，选择一个正样本，一个负样本，然后用BCE loss训练;
#     + Zone graph如何选择众多可能的operation？
#       随机生成N个样本（以present shape为条件），这N个样本和target shape做匹配，其中最好一个的next step
#       是正样本，最差一个的next step是负样本。
#       我可以按照这种方式制造大量的样本做训练
#     """
"""
继承ExtBaseDecoderV2_Cross, 对forward进行一些修改, 输入不变，输出变为一个probability，表示当前prompt + token的好坏
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dataloader.config import *
from baseline.model.layers.transformer import TransformerDecoder
from baseline.model.layers.improved_transformer import TransformerDecoderLayerImproved
from ps_cad.config import *
from ps_cad.model.decoder import ExtBaseDecoderV2_Cross


class PromptSelectionDecoder(ExtBaseDecoderV2_Cross):
    def __init__(self, mode, plane_prompt, step_prompt, prev_ext_prompt, plane_embedding_mode='Cross'):
        super().__init__(mode, plane_prompt, step_prompt, prev_ext_prompt, plane_embedding_mode)
        layers = TransformerDecoderLayerImproved(d_model=self.embed_dim, nhead=DECODER_CONFIG['num_heads'],
                                                 dim_feedforward=DECODER_CONFIG['hidden_dim'],
                                                 dropout=DECODER_CONFIG['dropout_rate'])
        self.network = TransformerDecoder(layers, DECODER_CONFIG['num_layers'] - 2, nn.LayerNorm(self.embed_dim))
        self.logit = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.ReLU(),
            nn.Linear(self.embed_dim, 2)
        )

    def forward(
            self, ext, latent_pcd, latent_pcd_mask, prev_ext, prev_ext_mask,
            plane_prompt=None, step_prompt=None, return_dec_out=False, ext_mask=None
    ):
        """
        :param ext:
        :param latent_pcd:
        :param latent_pcd_mask:
        :param prev_ext:
        :param prev_ext_mask:
        :param plane_prompt:
        :param step_prompt:
        :param return_dec_out:
        :param ext_mask: 遇到可能存在的ext只有一个0的情况，因此ext的长度可变，所以需要ext mask
        :return:
        """
        bs, _, _ = latent_pcd.shape
        latent_pcd = self.pcd_chn_align(latent_pcd)
        seq_token = self.seq_token.repeat(bs, 1, 1)
        prev_embed_inputs = torch.empty([bs, 0, self.embed_dim], dtype=torch.float32, device=latent_pcd.device)
        prev_embed_mask = torch.empty([bs, 0], dtype=torch.bool, device=latent_pcd.device)
        pos_start_token = MAX_EXT + 1
        if self.prev_ext_prompt:
            prev_embed_inputs = self.ext_embed(prev_ext)
            prev_embed_inputs = torch.cat([prev_embed_inputs, seq_token], dim=1)
            prev_embed_mask = torch.cat([prev_embed_mask, prev_ext_mask], dim=1)
            pos_start_token -= (prev_ext.shape[1] + 1)

        if self.plane_prompt:
            normal, plane_embedding = plane_prompt
            normal_inputs = self.normal_embedding(normal).unsqueeze(1)  # b,1,256
            plane_embedding = self.pcd_chn_align(plane_embedding).transpose(1, 2).contiguous()  # b,256,64
            plane_embedding = self.weighted_pos(plane_embedding).transpose(1, 2)  # b,6,256
            plane_inputs = torch.cat([normal_inputs, plane_embedding, seq_token], dim=1)
            prev_embed_inputs = torch.cat([prev_embed_inputs, plane_inputs], dim=1)

        if self.step_prompt:
            step_inputs = self.step_embedding(step_prompt).unsqueeze(1)
            step_inputs = torch.cat([step_inputs, seq_token], dim=1)
            prev_embed_inputs = torch.cat([prev_embed_inputs, step_inputs], dim=1)

        prev_embed_inputs = torch.cat([prev_embed_inputs, seq_token], dim=1)

        # concat all embedding, prev input, prompts, current input
        embed_inputs = self.ext_embed(ext)
        decoder_input = self.pos_embed(
            torch.cat([prev_embed_inputs, embed_inputs], dim=1).transpose(0, 1), start_token=0)

        # mask, 将下三角attn mask换成全0的attn mask
        # NOTE: 将step prompt的部分mask掉
        nopeak_mask = torch.zeros([decoder_input.shape[0], decoder_input.shape[0]], dtype=torch.float32).cuda()
        L, S = nopeak_mask.shape
        nopeak_mask = nopeak_mask.unsqueeze(0).repeat(bs, 1, 1)  # masked with -inf
        # prev_embed_inputs (prompts) mask
        mask_pad = torch.zeros([bs, self.LEN_PROMPT - 2], dtype=torch.long, device=latent_pcd.device)
        mask_step_pad = torch.ones([bs, 2], dtype=torch.long, device=latent_pcd.device)
        mask_idx = torch.cat([prev_embed_mask.to(torch.long), mask_pad, mask_step_pad], dim=1)
        prom_mask_onerow = torch.where(mask_idx == 0, 0., float('-inf')).unsqueeze(1)
        prom_mask = prom_mask_onerow.repeat(1, L, 1)  # bs,L,?
        self_mask = torch.eye(L).cuda().unsqueeze(0).repeat(bs, 1, 1)  # bs,L,L
        self_mask = self_mask[:, :, :prom_mask.shape[-1]]
        self_mask = torch.where(self_mask > 0, 0., float('-inf'))
        prom_mask = torch.where(self_mask >= prom_mask, self_mask, prom_mask)

        dec_mask = torch.cat([prom_mask, nopeak_mask[:, :, prom_mask.shape[-1]:]], dim=2)
        dec_mask = dec_mask.unsqueeze(1).repeat(1, DECODER_CONFIG['num_heads'], 1, 1)
        dec_mask = dec_mask.view(-1, L, S)
        # latent_pcd_mask
        latent_pcd_mask = torch.where(latent_pcd_mask == 0, 0., float('-inf'))
        latent_pcd_mask = latent_pcd_mask[:, None, None, :].repeat(1, DECODER_CONFIG['num_heads'], L, 1)
        latent_pcd_mask = latent_pcd_mask.view(bs * DECODER_CONFIG['num_heads'], L, -1)
        # Decoder
        # TODO:将 latent_pcd_mask 从全0换成有0有1后，需要构造memory_mask
        decoder_out = self.network(tgt=decoder_input, memory=latent_pcd.transpose(0, 1), memory_mask=latent_pcd_mask,
                                   memory_key_padding_mask=None, tgt_mask=dec_mask)
        decoder_out = decoder_out.transpose(0, 1)
        logits = self.logit(decoder_out)
        return logits[:, -1, :]  # bs,1
