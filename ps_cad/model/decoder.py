import torch.nn as nn
import torch
import torch.nn.functional as F
import numpy as np

from scipy.optimize import linear_sum_assignment
from dataloader.config import *
from ps_cad.config import *
from baseline.model.network import PositionalEncoding, Embedder, top_k_top_p_filtering

from baseline.model.layers.transformer import TransformerDecoder, TransformerEncoder
from baseline.model.layers.improved_transformer import TransformerDecoderLayerImproved, \
        TransformerDecoderLayerImproved_v2



class ExtBaseDecoder(nn.Module):
    # NOTE: 在所有的ExtDecoder sequence中，0是sequence end token, self.seq_token是separator，
    #   在prev ext 中，不能出现任何0 token
    LEN_PROMPT = 0
    def __init__(self, mode, plane_prompt=True, step_prompt=True, prev_ext_prompt=True, with_cls=False):
        super(ExtBaseDecoder, self).__init__()

        self.embed_dim = DECODER_CONFIG['embed_dim']
        # 用于判断该decoder中是否有plane prompt引导输出
        self.plane_prompt = plane_prompt
        self.step_prompt = step_prompt
        self.prev_ext_prompt = prev_ext_prompt
        # if prev_ext_prompt is True, use prev_ext_mask, else use all -inf mask

        self.seq_token = nn.Parameter(torch.empty([1, 1, self.embed_dim])) # separator
        nn.init.xavier_uniform_(self.seq_token)

        if plane_prompt:
            self.normal_embedding = nn.Linear(3, self.embed_dim)  # 将normal变成一个embedding
            self.LEN_PROMPT += 5  # plane parameter前后的两个separate token
            # 将64个点的位置向量(b,64,384)加权成(b,6,384),再变成(b,6,256),在BaseDecoder中已经分配了3个token的位置
            self.weighted_pos = nn.MultiheadAttention(embed_dim=self.embed_dim, num_heads=4, batch_first=True)
            self.plane_embedding = Embedder(6, self.embed_dim)  # 假设plane embedding最终有6个token
        if step_prompt:
            self.step_embedding = nn.Linear(MAX_BOX, self.embed_dim)
            self.LEN_PROMPT += 2 # step prompt后跟一个separate token

        self.ext_embed = Embedder(2 ** CAD_BIT + EXT_PAD, self.embed_dim)

        # 加了个1， 是separate token
        self.pos_embed = PositionalEncoding(max_len=MAX_EXT + 1 + self.LEN_PROMPT + MAX_EXT, d_model=self.embed_dim)
        self.mode = mode

        layers = TransformerDecoderLayerImproved(d_model=self.embed_dim, nhead=DECODER_CONFIG['num_heads'],
                                                 dim_feedforward=DECODER_CONFIG['hidden_dim'],
                                                 dropout=DECODER_CONFIG['dropout_rate'])
        self.network = TransformerDecoder(layers, DECODER_CONFIG['num_layers'], nn.LayerNorm(self.embed_dim))

        self.logit = nn.Linear(self.embed_dim, 2 ** CAD_BIT + EXT_PAD)
        self.pcd_chn_align = nn.Linear(DECODER_CONFIG['input_dim'], self.embed_dim)


    def forward(
            self, ext, latent_pcd, latent_pcd_mask, prev_ext, prev_ext_mask,
            plane_prompt=None, step_prompt=None, return_dec_out=False, mask_prompt=False
    ):
        raise NotImplementedError('Extrude Base Module do not implement forward.')


    def load_state_dict(self, state_dict, load_pos_embed=False, strict=True):
        if self.training and not load_pos_embed:
            final_state_dict = {}
            for k, v in state_dict.items():
                if 'pos_embed' not in k:
                    final_state_dict[k] = v
            return super(ExtBaseDecoder, self).load_state_dict(final_state_dict, strict)
        else:
            return super(ExtBaseDecoder, self).load_state_dict(state_dict, strict)


    def sample_transform(
            self, latent_pcd, latent_pcd_mask, prev_ext, prev_ext_mask,
            plane_prompt=None, step_prompt=None, top_k=1, top_p=1, return_plane_prompt=False,
            mask_prompt=False
    ):
        """
        :param latent_pcd:
        :param latent_pcd_mask:
        :param prev_ext:
        :param prev_ext_mask:
        :param plane_prompt:
        :param step_prompt:
        :param top_k:
        :param top_p:
        :param return_plane_prompt:
        :return: if return_plane_prompt == True:
                    list(np.ndarray(11), len=n), np.ndarray(n)
                else:
                    list(np.ndarray(11), len=n)
        """
        # 若对点云进行变换，需要先单独预测extrude，因此self.sample()不能用，重新写一个self.sample_transform
        cad_samples = []
        plane_samples = []
        n_samples = latent_pcd.shape[0]
        plane_idxes = np.arange(0, latent_pcd.shape[0], 1)
        for k in range(EXT_SEQ + 1):
            if k == 0:  ext_seq = [None] * n_samples
            idx = -1
            with torch.no_grad():
                p_pred = self.forward(
                    ext_seq, latent_pcd, latent_pcd_mask, prev_ext, prev_ext_mask,
                    plane_prompt=plane_prompt, step_prompt=step_prompt, mask_prompt=mask_prompt
                )
                p_logits = p_pred[:, idx, :]

            next_exts = []
            for logit in p_logits:
                filtered_logits = top_k_top_p_filtering(logit, top_k=top_k, top_p=top_p)
                next_ext = torch.multinomial(F.softmax(filtered_logits, dim=-1), 1)
                next_exts.append(next_ext.item())
            next_exts = np.vstack(next_exts)  # [BS, 1]

            # Add next tokens
            nextp_seq = torch.LongTensor(next_exts).view(len(next_exts), 1).cuda()
            if k == 0:  ext_seq = nextp_seq
            else:       ext_seq = torch.cat([ext_seq, nextp_seq], 1)

            # Early stopping, each stopping is strictly following the single extrude sequence length
            done_idxes = np.where(next_exts == 0)[0]
            if len(done_idxes) > 0:
                done_exts = ext_seq[done_idxes]
                for ext, done_idx in zip(done_exts, done_idxes):
                    ext = ext.detach().cpu().numpy()
                    if ext.shape[0] == EXT_SEQ + 1:
                        cad_samples.append(ext[np.newaxis, :].astype(np.float32))
                        plane_samples.append(plane_idxes[done_idx])

            left_idx = np.where(next_exts != 0)[0]
            if len(left_idx) == 0:
                break  # no more jobs to do
            else:
                ext_seq = ext_seq[left_idx]
                latent_pcd = latent_pcd[left_idx]
                latent_pcd_mask = latent_pcd_mask[left_idx]
                normal, center = plane_prompt
                plane_prompt = (normal[left_idx], center[left_idx])
                step_prompt = step_prompt[left_idx]
                prev_ext = prev_ext[left_idx]
                prev_ext_mask = prev_ext_mask[left_idx]
                plane_idxes = plane_idxes[left_idx]

        if return_plane_prompt:
            if len(plane_samples) == 0:
                return cad_samples, plane_samples
            return cad_samples, np.hstack(plane_samples)
        else:
            return cad_samples


    def get_logits(
            self, ext_sample, ext_gt, latent_pcd, latent_pcd_mask,
            prev_ext, prev_ext_mask, plane_prompt=None, step_prompt=None
    ):
        ext_sample = torch.from_numpy(ext_sample).to(latent_pcd_mask.device).to(torch.long)
        pred = self.forward(
            ext_sample[:-1].unsqueeze(0), latent_pcd, latent_pcd_mask,
            prev_ext, prev_ext_mask, plane_prompt=plane_prompt, step_prompt=step_prompt
        )
        gt = ext_gt[:, :pred.shape[1]]
        loss_ext = F.cross_entropy(pred[0], gt[0]).cpu().item()
        return loss_ext


    def get_edit_distance(self, ext_sample, ext_gt):
        # 由于没有长度不一致，因此只需要对比ext_sample和ext_gt中哪些字符不一致即可
        ext_gt = ext_gt.cpu().numpy()
        edit_dist = np.sum(ext_sample != ext_gt[0])
        return edit_dist



class ExtBaseDecoderV2_Cross(ExtBaseDecoder):
    # NOTE: 将latent_pcd从self attn放到cross attn中, 这样做的理由是，认为stage0充分地对pcd feature 和 sequence feature对齐
    #   它们的特征已经变换到了同样的特征空间之中
    def __init__(self, mode, plane_prompt, step_prompt, prev_ext_prompt, plane_embedding_mode='Cross'):
        super(ExtBaseDecoderV2_Cross, self).__init__(mode, plane_prompt, step_prompt, prev_ext_prompt)
        self.plane_embed_mode = plane_embedding_mode
        if self.plane_prompt:
            self.LEN_PROMPT += 3
            # 将64个点的位置向量(b,64,384)加权成(b,6,384),再变成(b,6,256),在BaseDecoder中已经分配了3个token的位置
            if plane_embedding_mode == 'Linear':
                self.weighted_pos = nn.Linear(64, 6)


    def forward(
            self, ext, latent_pcd, latent_pcd_mask, prev_ext, prev_ext_mask,
            plane_prompt=None, step_prompt=None, return_dec_out=False, mask_prompt=False
    ):
        """ forward pass """

        if ext[0] is None:
            bs, seqlen = len(ext), 0
        else:
            bs, seqlen = ext.shape[0], ext.shape[1]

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
            normal, plane_pos_feat = plane_prompt
            normal_inputs = self.normal_embedding(normal).unsqueeze(1)  # b,1,256
            if self.plane_embed_mode == 'Cross':
                plane_pos_feat = self.pcd_chn_align(plane_pos_feat)  # b,64,256
                plane_token = torch.arange(0, 6, 1, dtype=torch.long).view(1, -1).cuda()
                plane_token = plane_token.repeat(bs, 1)
                prompt_inputs = self.plane_embedding(plane_token)  # bs,6,self.embed_dim
                plane_embedding, _ = self.weighted_pos(query=prompt_inputs, key=plane_pos_feat, value=plane_pos_feat)
            elif self.plane_embed_mode == 'Linear':
                plane_embedding = self.pcd_chn_align(plane_pos_feat).transpose(1, 2).contiguous()  # b,256,64
                plane_embedding = self.weighted_pos(plane_embedding).transpose(1, 2)  # b,6,256
            plane_inputs = torch.cat([normal_inputs, plane_embedding, seq_token], dim=1)
            prev_embed_inputs = torch.cat([prev_embed_inputs, plane_inputs], dim=1)

        if self.step_prompt:
            step_inputs = self.step_embedding(step_prompt).unsqueeze(1)
            step_inputs = torch.cat([step_inputs, seq_token], dim=1)
            prev_embed_inputs = torch.cat([prev_embed_inputs, step_inputs], dim=1)

        prev_embed_inputs = torch.cat([prev_embed_inputs, seq_token], dim=1)

        # concat all embedding, prev input, prompts, current input
        if seqlen > 0:
            embed_inputs = self.ext_embed(ext)
            # NOTE:本来认为应该根据prev_ext_prompt确定pos token位置，训练时发现, start_token为0也可以训练的很好;
            decoder_input = self.pos_embed(
                torch.cat([prev_embed_inputs, embed_inputs], dim=1).transpose(0, 1), start_token=0)
        else:
            decoder_input = self.pos_embed(prev_embed_inputs.transpose(0, 1), start_token=0)

        # mask
        nopeak_mask = torch.nn.Transformer.generate_square_subsequent_mask(decoder_input.shape[0]).cuda()
        L, S = nopeak_mask.shape
        nopeak_mask = nopeak_mask.unsqueeze(0).repeat(bs, 1, 1)  # masked with -inf
        # prev_embed_inputs (prompts) mask

        # 对mask_pad的bs维度上做随机的取反，确保mask_pad中有5 - 10%的batch是全1，模拟不依赖任何prompt输出sequence的情况；
        if self.training and mask_prompt:
            rand = torch.rand(bs, 1)
            mask_pad = (rand < 0.2)
            mask_pad = mask_pad.to(torch.long).cuda().repeat(1, self.LEN_PROMPT)
        else:
            mask_pad = torch.zeros([bs, self.LEN_PROMPT], dtype=torch.long, device=latent_pcd.device)
            if mask_prompt: # inference阶段如果将mask_prompt置为True,则不依赖任何prompt重建序列;
                mask_pad = mask_pad + 1

        mask_idx = torch.cat([prev_embed_mask.to(torch.long), mask_pad], dim=1)
        prom_mask_onerow = torch.where(mask_idx == 0, 0., float('-inf')).unsqueeze(1)
        prom_mask = prom_mask_onerow.repeat(1, L, 1)
        self_mask = torch.eye(L).cuda().unsqueeze(0).repeat(bs, 1, 1)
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

        if return_dec_out:
            return logits[:, -(seqlen + 1):, :], decoder_out[:, -(seqlen + 1):, :]
        else:
            return logits[:, -(seqlen + 1):, :]



class SketchBaseDecoder(nn.Module):
    LEN_PROMPT = 0
    def __init__(self, mode, plane_prompt=True, step_prompt=True):
        super().__init__()
        self.embed_dim = DECODER_CONFIG['embed_dim']
        self.plane_prompt = plane_prompt
        self.step_prompt = step_prompt
        self.coord_embed_x = Embedder(2 ** CAD_BIT + SKETCH_PAD, self.embed_dim)
        self.coord_embed_y = Embedder(2 ** CAD_BIT + SKETCH_PAD, self.embed_dim)
        self.pixel_embeds = Embedder(2 ** CAD_BIT * 2 ** CAD_BIT + SKETCH_PAD, self.embed_dim)
        self.pos_embed = PositionalEncoding(max_len=MAX_CAD, d_model=self.embed_dim)
        self.mode = mode
        self.seq_token = nn.Parameter(torch.empty([1, 1, self.embed_dim]))  # separator
        nn.init.xavier_uniform_(self.seq_token)

        if plane_prompt:
            self.normal_embedding = nn.Linear(3, self.embed_dim)  # 将normal变成一个embedding
            self.LEN_PROMPT += 8  # plane parameter前一个separate token
            # 将64个点的位置向量(b,64,384)加权成(b,6,384),再变成(b,6,256),
            self.weighted_pos = nn.MultiheadAttention(embed_dim=self.embed_dim, num_heads=4, batch_first=True)
            self.plane_embedding = Embedder(6, self.embed_dim)  # 假设plane embedding最终有6个token

        if step_prompt:
            self.step_embedding = nn.Linear(MAX_BOX, self.embed_dim)
            self.LEN_PROMPT += 2  # step prompt后跟一个separate token

        layers = TransformerDecoderLayerImproved(d_model=self.embed_dim, nhead=DECODER_CONFIG['num_heads'],
                                                 dim_feedforward=DECODER_CONFIG['hidden_dim'],
                                                 dropout=DECODER_CONFIG['dropout_rate'])
        self.network = TransformerDecoder(layers, DECODER_CONFIG['num_layers'], nn.LayerNorm(self.embed_dim))
        self.pixel_logit = nn.Linear(self.embed_dim, 2 ** CAD_BIT * 2 ** CAD_BIT + SKETCH_PAD)
        self.pcd_chn_align = nn.Linear(DECODER_CONFIG['input_dim'], self.embed_dim)

        self.pixel2xy = {}
        x = np.linspace(0, 2 ** CAD_BIT - 1, 2 ** CAD_BIT)
        y = np.linspace(0, 2 ** CAD_BIT - 1, 2 ** CAD_BIT)
        xx, yy = np.meshgrid(x, y)
        xy_grid = (np.array((xx.ravel(), yy.ravel())).T).astype(int)
        for pixel, xy in enumerate(xy_grid):
            self.pixel2xy[pixel] = xy + SKETCH_PAD


    def forward(self, pixel, coord, latent_pcd, latent_pcd_mask, plane_prompt=None, step_prompt=None, mask_prompt=False):
        raise NotImplementedError


    def sample_transform(self, latent_pcd, latent_pcd_mask, ext_samples, xy_plane_prompt=None, step_prompt=None,
                         top_k=1, top_p=0, end_token=0, return_ext_sample_idx=False, mask_prompt=False):
        """
        考虑到这是重建任务，不需要模型有很强的多样性，因此我们不考虑top-k, top-p使用HNC-CAD的配置，
            我们就采集max logits的结果即可；
        为了预测多个不同的proposal，我们应该给予不同的prompt；
        先完成只有一个promposal的decoder

        :param latent_pcd: (proposal, n_center, dim_pcd)
        :param latent_pcd_mask: (proposal, n_center)
        :param ext_samples: list(np.array, len=num_ext) / np.array(num_ext, len_ext)
        :param xy_plane_prompt: if does, (normal(n,3), center(n,64,c)), otherwise None, 变换过的点云在xy平面上的prompt
        :param step_prompt: if does, ()
        :param top_k:
        :param top_p:
        :param end_token:
        :return:
        """
        n_samples = latent_pcd.shape[0]
        assert  n_samples == len(ext_samples), \
            'In sketch decoder, ext_samples must be completely aligned with latent pcd.'
        if xy_plane_prompt is not None:
            assert n_samples == xy_plane_prompt[0].shape[0], \
                'In sketch decoder, xy_plane_prompt must be completely aligned with latent pcd.'

        pix_samples, xy_samples, cad_samples = [], [], []  # sketch 参数，sketch-extrude参数存放数组
        ext_samples_idxes, ext_idxes = [], np.arange(0, latent_pcd.shape[0], 1)  # extrude index参数存放数组;

        for k in range(MAX_CAD):
            if k == 0:
                pixel_seq, xy_seq = [None] * n_samples, [None] * n_samples

            with torch.no_grad():
                p_pred = self.forward(
                    pixel_seq, xy_seq, latent_pcd, latent_pcd_mask,
                    xy_plane_prompt, step_prompt, mask_prompt=mask_prompt
                )
                p_logits = p_pred[:, -1, :]

            next_pixels, next_xys = [], []
            for logit in p_logits:
                filtered_logits = top_k_top_p_filtering(logit, top_k=top_k, top_p=top_p)
                next_pixel = torch.multinomial(F.softmax(filtered_logits, dim=-1), 1)
                next_pixels.append(next_pixel.item())

            # Convert pixel index to xy coordinate
            for pixel in next_pixels:
                if pixel >= SKETCH_PAD:     xy = self.pixel2xy[pixel - SKETCH_PAD]
                else:       xy = np.array([pixel, pixel]).astype(int)
                next_xys.append(xy)
            next_xys, next_pixels = np.vstack(next_xys), np.vstack(next_pixels)   # [BS, 2], [BS, 1]

            # NOTE: Add next tokens
            nextp_seq = torch.LongTensor(next_pixels).view(len(next_pixels), 1).cuda()
            nextxy_seq = torch.LongTensor(next_xys).unsqueeze(1).cuda()
            if k == 0:
                pixel_seq = nextp_seq
                xy_seq = nextxy_seq
            else:
                pixel_seq = torch.cat([pixel_seq, nextp_seq], 1)
                xy_seq = torch.cat([xy_seq, nextxy_seq], 1)

            # Early stopping, since sketch validness is hard to check, we return a cad_sample once the sketch end signal
            #  is found
            done_idxes = np.where(next_pixels == end_token)[0]
            if len(done_idxes) > 0:
                done_pixs = pixel_seq[done_idxes]
                done_xys = xy_seq[done_idxes]
                done_exts = [ext_samples[idx] for idx in done_idxes]

                for pix, xy, ext, done_idx in zip(done_pixs, done_xys, done_exts, done_idxes):
                    pix = pix.detach().cpu().numpy()
                    xy = xy.detach().cpu().numpy()
                    pix_samples.append(pix)
                    xy_samples.append(xy)
                    cad_samples.append([xy, ext])
                    ext_samples_idxes.append(ext_idxes[done_idx])

            left_idx = np.where(next_pixels != end_token)[0]
            if len(left_idx) == 0:
                break  # no more jobs to do
            else:
                pixel_seq = pixel_seq[left_idx]
                xy_seq = xy_seq[left_idx]
                latent_pcd = latent_pcd[left_idx]
                latent_pcd_mask = latent_pcd_mask[left_idx]
                normal, center = xy_plane_prompt
                xy_plane_prompt = (normal[left_idx], center[left_idx])
                step_prompt = step_prompt[left_idx]
                ext_idxes = ext_idxes[left_idx]
                ext_samples = ext_samples[left_idx]

        if return_ext_sample_idx:
            if len(ext_samples_idxes) == 0:
                return cad_samples, ext_samples_idxes
            return cad_samples, np.hstack(ext_samples_idxes)
        else:
            return cad_samples


    def bipartite_matching(self, points_set_gt, points_set_pred):
        """基于二维坐标点的 bipartite matching"""
        num_points_set1 = points_set_gt.shape[0]
        num_points_set2 = points_set_pred.shape[0]
        points_set_gt = points_set_gt.cpu().numpy()
        points_set_pred = points_set_pred.cpu().numpy()
        # 构建二维距离矩阵
        points_set_gt2pred = points_set_gt[:, np.newaxis, :].repeat(num_points_set2, axis=1)
        points_set_pred2gt = points_set_pred[np.newaxis, :, :].repeat(num_points_set1, axis=0)
        distance_matrix = np.linalg.norm(points_set_gt2pred - points_set_pred2gt, axis=-1)  # n_set1, n_set2

        # 利用线性优化库进行匹配, 根据row_ind调整points_set_pred对应的logits的顺序;
        row_ind, col_ind = linear_sum_assignment(distance_matrix)
        return row_ind, col_ind


    def get_logits(self, xy_sample, xy_gt, pix_gt, latent_pcd, latent_pcd_mask, plane_prompt, step_prompt):
        # 根据预测的xy_sample，还原pixel_sample;
        topo_sample = xy_sample[:,0] < SKETCH_PAD  # 属于拓扑token的标识
        inv_topo_sample = ~topo_sample  # 属于坐标token的标识
        topo_token = xy_sample[:,0] * topo_sample.astype(int)
        temp = xy_sample - SKETCH_PAD
        temp1 = (temp[:, 1] * 2 ** CAD_BIT + temp[:, 0] + SKETCH_PAD) * inv_topo_sample.astype(int)
        pixel_sample = temp1 + topo_token

        # 根据预测的pixel_sample，还原网络模型预测的pixel score
        pixel_sample = torch.from_numpy(pixel_sample).to(latent_pcd_mask.device).to(torch.long)
        xy_sample = torch.from_numpy(xy_sample).to(latent_pcd_mask.device).to(torch.long)
        pred_score = self.forward(
            pixel_sample[:-1].unsqueeze(0), xy_sample[:-1].unsqueeze(0), latent_pcd, latent_pcd_mask,
            plane_prompt=plane_prompt, step_prompt=step_prompt
        )

        # 获取sample中的coord子序列
        inv_topo_sample = torch.from_numpy(inv_topo_sample).to(latent_pcd_mask.device)
        coord_sample = xy_sample[inv_topo_sample]  # [pred_valid, 2]

        # 获取gt中的coord子序列
        gt_is_coord = pix_gt[0] > (SKETCH_PAD - 1)
        coord_gt = xy_gt[0][gt_is_coord]  # [gt_valid, 2]
        pixel_gt = pix_gt[0][gt_is_coord]  # [gt_valid]

        # 利用bipartite matching 匹配gt和sample的坐标子序列，然后计算匹配好的 NLL loss
        gt_ind, pred_ind = self.bipartite_matching(coord_gt, coord_sample)
        pred_score_bipartite = pred_score[0][pred_ind] + 1e-4
        ske_NLL_loss = F.cross_entropy(pred_score_bipartite,  pixel_gt[gt_ind])
        return ske_NLL_loss.cpu().item()


    def get_edit_distance(self, ske_sample, pixel_gt, end_token=0):

        # 将xy_sample处理成 pixel_sample
        topo_sample = ske_sample[:, 0] < SKETCH_PAD  # 属于拓扑token的标识
        inv_topo_sample = ~topo_sample  # 属于坐标token的标识
        topo_token = ske_sample[:, 0] * topo_sample.astype(int)
        temp = ske_sample - SKETCH_PAD
        temp1 = (temp[:, 1] * 2 ** CAD_BIT + temp[:, 0] + SKETCH_PAD) * inv_topo_sample.astype(int)
        pixel_sample = temp1 + topo_token

        pixel_sample = pixel_sample.tolist()
        valid_ske_gt = pixel_gt != end_token
        pixel_gt = pixel_gt[valid_ske_gt].cpu().numpy().tolist()
        m, n = len(pixel_sample), len(pixel_gt)

        # Initialize a (m+1) x (n+1) DP table
        dp = [[0] * (n + 1) for _ in range(m + 1)]

        # Base cases
        for i in range(m + 1):
            dp[i][0] = i  # Deleting all characters from pixel_sample
        for j in range(n + 1):
            dp[0][j] = j  # Inserting all characters into pixel_sample

        # Fill the DP table
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if pixel_sample[i - 1] == pixel_gt[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1]  # Characters match, no cost
                else:
                    dp[i][j] = 1 + min(
                        dp[i - 1][j],  # Deletion
                        dp[i][j - 1],  # Insertion
                        dp[i - 1][j - 1]  # Substitution
                    )

        return dp[m][n]


class SketchBaseDecoderV3_Cross(SketchBaseDecoder):
    # NOTE: 使用cross attention作为latent_pcd, prompt_embedding, sketch_token_embedding的交互
    #   也就是说, latent_pcd作为key, memory； prompt_embedding+sketch_token_embedding作为query；
    #   可以不需要pcd feature再关注 sequence feature;
    def __init__(self, mode, plane_prompt=True, step_prompt=True, plane_embedding_mode='Cross'):
        super().__init__(mode, plane_prompt, step_prompt)
        self.plane_embed_mode = plane_embedding_mode
        if plane_prompt and plane_embedding_mode =='Linear':
                self.weighted_pos = nn.Linear(64, 6)

    def forward(self, pixel, coord, latent_pcd, latent_pcd_mask, plane_prompt=None, step_prompt=None, mask_prompt=False):
        """ forward pass """
        if pixel[0] is None:
            bs, seqlen = len(pixel), 0
        else:
            bs, seqlen = pixel.shape[0], pixel.shape[1]

        latent_pcd = self.pcd_chn_align(latent_pcd)
        seq_token = self.seq_token.repeat(bs, 1, 1)

        prompt_embed_inputs = torch.empty([bs, 0, self.embed_dim], dtype=torch.float32, device=latent_pcd.device)
        if self.plane_prompt:
            normal, plane_pos_feat = plane_prompt
            normal_inputs = self.normal_embedding(normal).unsqueeze(1)  # b,1,256
            if self.plane_embed_mode == 'Cross':
                plane_pos_feat = self.pcd_chn_align(plane_pos_feat)  # b,64,256
                plane_token = torch.arange(0, 6, 1, dtype=torch.long).view(1, -1).cuda()
                plane_token = plane_token.repeat(bs, 1)
                prompt_inputs = self.plane_embedding(plane_token)  # bs,6,self.embed_dim
                plane_embedding, _ = self.weighted_pos(query=prompt_inputs, key=plane_pos_feat, value=plane_pos_feat)

            elif self.plane_embed_mode == 'Linear':
                plane_embedding = self.pcd_chn_align(plane_pos_feat).transpose(1, 2).contiguous()  # b,256,64
                plane_embedding = self.weighted_pos(plane_embedding).transpose(1, 2)  # b,6,256

            plane_inputs = torch.cat([normal_inputs, plane_embedding], dim=1)
            prompt_embed_inputs = torch.cat([seq_token, plane_inputs], dim=1)

        if self.step_prompt:
            step_inputs = self.step_embedding(step_prompt).unsqueeze(1)
            prompt_embed_inputs = torch.cat([prompt_embed_inputs, seq_token, step_inputs], dim=1)

        # predicting(training) Token embedding, only these token are positioned
        if seqlen > 0:
            coord_embed = self.coord_embed_x(coord[..., 0]) + self.coord_embed_y(coord[..., 1])  # [bs, vlen, dim]
            pixel_embed = self.pixel_embeds(pixel)
            embed_inputs = pixel_embed + coord_embed
            decoder_input = self.pos_embed(torch.cat([seq_token, embed_inputs], dim=1).transpose(0, 1))
        else:
            decoder_input = self.pos_embed(seq_token.transpose(0, 1))

        # concat latent pcd into decoder input
        decoder_input = torch.cat([prompt_embed_inputs.transpose(0, 1), decoder_input], dim=0)

        # input to decoder
        L, _, _ = decoder_input.shape
        nopeak_mask = torch.nn.Transformer.generate_square_subsequent_mask(L).cuda()  # masked with -inf
        nopeak_mask = nopeak_mask.unsqueeze(0).repeat(bs, 1, 1)
        if self.training and mask_prompt:
            # 存在一定概率，使得prom_mask被挡住；
            rand = torch.rand(bs, 1)
            mask_pad = (rand < 0.1)
            mask_idx = mask_pad.to(torch.long).cuda().repeat(1, L - seqlen)

        else:
            mask_idx = torch.zeros([bs, L - seqlen], dtype=torch.long, device=latent_pcd.device)
            if mask_prompt: # inference阶段如果将mask_prompt置为True,则不依赖任何prompt重建序列;
                mask_idx = mask_idx + 1

        prom_mask_onerow = torch.where(mask_idx == 0, 0., float('-inf')).unsqueeze(1)
        prom_mask = prom_mask_onerow.repeat(1, L, 1)
        self_mask = torch.eye(L).cuda().unsqueeze(0).repeat(bs, 1, 1)
        self_mask = self_mask[:, :, :prom_mask.shape[-1]]
        self_mask = torch.where(self_mask > 0, 0., float('-inf'))
        prom_mask = torch.where(self_mask >= prom_mask, self_mask, prom_mask)

        if seqlen == 0:
            dec_mask = prom_mask
        else:
            dec_mask = torch.cat([prom_mask, nopeak_mask[:, :, -seqlen:]], dim=2)
        dec_mask = dec_mask.unsqueeze(1).repeat(1, DECODER_CONFIG['num_heads'], 1, 1)
        dec_mask = dec_mask.view(-1, *dec_mask.shape[-2:])

        latent_pcd_mask = latent_pcd_mask[:, None, None, :].repeat(1, DECODER_CONFIG['num_heads'], L, 1)
        latent_pcd_mask = latent_pcd_mask.view(bs * DECODER_CONFIG['num_heads'], L, -1)
        latent_pcd_mask = torch.where(latent_pcd_mask == 1, float('-inf'), 0.)

        decoder_out = self.network(
            tgt=decoder_input, memory=latent_pcd.transpose(0, 1), memory_mask=latent_pcd_mask, tgt_mask=dec_mask
        )
        decoder_out = decoder_out.transpose(0, 1)
        pixel_logits = self.pixel_logit(decoder_out)
        return pixel_logits[:, -(seqlen + 1):, :]








