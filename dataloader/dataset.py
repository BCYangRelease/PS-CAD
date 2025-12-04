import torch
import numpy as np
import pickle
import random
import h5py
from dataloader.config import *
from tqdm import tqdm
from plyfile import PlyData

"""
__init__()
CADData                     <=== CADTestData            (基础类,用于HNC-CAD等baseline的接口数据集)
    ||
CADDataFinal                <=== CADDataFinal_Sketch    (将多步sequence拆分，计算sketch transformation matrix)
    ||                              ||
CADDataFinal_Stage1Cross    <=== CADDataFinal_Sketch_Stage1Cross    (针对每一步数据抽取prompt，retain_label，进行augmentation)
"""
class CADData(torch.utils.data.Dataset):
    """ CAD dataset """
    """
    + loop_unique_num, profile_unique_num, solid_unique_num是不重叠的
    + 根据solid_data, profile_data, loop_data中的数据index获取pcd， cad_data,这是因为cad_path和solid_data等
    是配套的，都是HNC-CAD生成的结果；
    """
    def __init__(self,
         cad_path, pcd_path, solid_path, profile_path,
         loop_path, mode, is_training=True, start_idx=1000, end_idx=5000, pre_fps_pcd_pth=None,
         random_pcd_mask=MAX_PCD, invalid_solid_uid_pth='data/Work3_debug/invalid_cad_ours.txt',
    ):
        """

        :param cad_path: HNC-CAD 准备的 CAD 序列数据，train/val/test.pkl;
        :param pcd_path:
        :param solid_path:
        :param profile_path:
        :param loop_path:
        :param mode:
        :param is_training:
        :param start_idx:
        :param end_idx:
        :param pre_fps_pcd_pth:
        :param random_pcd_mask:
        :param invalid_solid_uid_pth:

        + pcd_path和pre_fps_pcd_pth只有一个有效即可, pcd_path, pre_fps_pcd_pth：
        pcd_path 要求点云采样后就处理成 shape = (num_cluster, cluster)的形式，pcd_path中，pcd_full存储在 last step中
        pre_fps_pcd_pth要求点云采样后将cluster center、cluster neighbor分开保存；
              pre_fps_pcd_pth中，pcd_full存储在first step中
              值得注意，pre_fps_pch_pth在 CADData的某些派生类中不支持使用；
        """
        # Load data
        with open(cad_path, 'rb') as f:
            cad_data = pickle.load(f)

        if pre_fps_pcd_pth is not None:
            pre_fps_pcd = h5py.File(pre_fps_pcd_pth, 'r')
            self.pre_fps_pcd_center = pre_fps_pcd['Center'][:]
            self.pre_fps_pcd_nei = pre_fps_pcd['Neighbor'][:]
            key = pre_fps_pcd['KEY'][:].astype('U12')
            self.pre_fps_pcd = {}
            for idx, k in enumerate(key):
                self.pre_fps_pcd[k] = idx
            pre_fps_pcd.close()
            del key
        else: self.pre_fps_pcd = None

        if pcd_path is not None:
            pcd = h5py.File(pcd_path, 'r')  #
            self.pcd = pcd['PCD'][:]
            key = pcd['KEY'][:].astype('U12')
            self.pcd_data = {}
            for idx, k in enumerate(key):
                self.pcd_data[k] = idx
            pcd.close()
            del key
        else: self.pcd_data = None

        self.random_pcd_mask = random_pcd_mask
        self.mode = mode
        self.is_training = is_training

        # Find valid sequence data item in cad_path
        self.data = []
        print("Loading dataset...")
        if start_idx == -1 and end_idx == -1:
            cads = cad_data
        else:
            cads = cad_data[start_idx: end_idx]

        # 判断solid_path的目的:
        # + 数据集支持两个版本，分别对应HNC-CAD中的 train.pkl, train_deduplicate.pkl;
        # + 如果是train.pkl，HNC-CAD没有提供对应的solid/profile/loop code，因此不需要solid_path；
        # + 如果是tran_deduplicate.pkl，有提供对应的solid/.../... code，因此需要solid_path；
        if solid_path is not None:
            with open(solid_path, 'rb') as f:
                solid_data = pickle.load(f)
            self.solid_code = solid_data['content']
            with open(profile_path, 'rb') as f:
                profile_data = pickle.load(f)
            self.profile_code = profile_data['content']
            with open(loop_path, 'rb') as f:
                loop_data = pickle.load(f)
            self.loop_code = loop_data['content']

            self.solid_unique_num = solid_data['unique_num']
            self.profile_unique_num = profile_data['unique_num']
            self.loop_unique_num = loop_data['unique_num']
            invalid_solid_uid = []
            if invalid_solid_uid_pth is not None:
                with open(invalid_solid_uid_pth, 'r') as f:
                    cont = f.readline()
                    invalid_solid_uid = cont.split(',')[:-1]

            for cad in tqdm(cads):
                # Solid code
                cad_names = cad['name'].split('/')
                solid_uid = cad_names[-1]
                if solid_uid not in self.solid_code:
                    continue
                solid_code = self.solid_code[solid_uid] + self.loop_unique_num + self.profile_unique_num  # solid code index
                num_se = len(cad['cad_ext'])
                if invalid_solid_uid_pth is not None:
                    if solid_uid in invalid_solid_uid:  continue
                else:
                    # 访问h5文件树，判断数据是否合法，耗时
                    try:
                        if num_se != len(self.pcd_data[solid_uid].keys()):
                            # 生成的点云文件构造步骤和cmd步骤数目不匹配，无法用于训练
                            invalid_solid_uid.append(solid_uid + ',')
                            continue
                    except KeyError:
                        invalid_solid_uid.append(solid_uid + ',')
                        continue

                if self.mode == 'single_debug' and num_se > 1: continue  # skip multiple SE for reconstruct_uncond_single_PT.py

                sketchProfileCode = []
                sketchLoopCode = []
                valid = True
                for idx_se in range(num_se):
                    # Profile code
                    profile_uid = solid_uid+'_'+str(idx_se)
                    if profile_uid not in self.profile_code:
                        valid = False
                        continue
                    profile_code = self.profile_code[profile_uid] + self.loop_unique_num  # profile code index
                    sketchProfileCode.append(profile_code)

                    # LOOP code
                    loop_codes = []
                    num_loop = len(np.where(cad['cad_cmd'][idx_se]==3)[0])
                    for idx_loop in range(num_loop):
                        loop_uid = profile_uid+'_'+str(idx_loop)
                        if loop_uid not in self.loop_code:
                            valid=False
                            continue
                        loop_code = self.loop_code[loop_uid]  # Loop code index
                        loop_codes.append(loop_code)
                    sketchLoopCode.append(loop_codes)

                if not valid:
                    continue

                # Global cad parameters
                pixel_full, coord_full, ext_full = self.param2pix(cad)

                # Hierarchical codes (improved), 所有的code都是indices，不知道是什么作用
                total_code = []
                for bbox_code, loops in zip(sketchProfileCode, sketchLoopCode):
                    total_code += [-1] # loop
                    total_code += [bbox_code]
                    total_code += [-2] # bbox
                    total_code += loops
                total_code += [-3] # solid
                total_code += [solid_code]
                total_code += [-4] # END of cuboid
                total_code = np.array(total_code) + CODE_PAD

                if len(ext_full) > MAX_EXT:
                    ext_full = np.hstack([ext_full[:MAX_EXT - 1], np.array([0])])
                    sketch_end = np.where(pixel_full == 1)[0]
                    pixel_full = pixel_full[:sketch_end[MAX_BOX - 1] + 1]
                    pixel_full = np.hstack([pixel_full, np.array([0])])
                    coord_full = coord_full[:sketch_end[MAX_BOX - 1] + 1, :]
                    coord_full = np.vstack([coord_full, np.array([[0, 0]])])
                    num_se = MAX_BOX
                    # 将数据限制到5步之内，将5步之外的数据clip掉

                if len(pixel_full) > MAX_CAD or len(total_code) > MAX_CODE:
                    continue

                # Pad data
                pixels, sketch_mask = self.pad_pixel(pixel_full)
                coords = self.pad_coord(coord_full)
                exts, ext_mask = self.pad_ext(ext_full)
                total_code, code_mask = self.pad_code(total_code)

                vec_data = {}
                vec_data['pixel'] = pixels
                vec_data['coord'] = coords
                vec_data['ext'] = exts
                vec_data['sketch_mask'] = sketch_mask
                vec_data['ext_mask'] = ext_mask
                vec_data['code'] = total_code
                vec_data['code_mask'] = code_mask
                vec_data['num_se'] = num_se
                vec_data['cad'] = cad
                vec_data['pcd_name'] = solid_uid
                self.data.append(vec_data)

        else:
            for cad in tqdm(cads): # [:1000]
                # Solid code
                cad_names = cad['name'].split('/')
                solid_uid = cad_names[-1]
                num_se = len(cad['cad_ext'])
                # skip multiple SE for reconstruct_uncond_single_PT.py
                if self.mode == 'single_debug' and num_se > 1: continue
                pixel_full, coord_full, ext_full = self.param2pix(cad)

                if len(ext_full) > MAX_EXT:
                    ext_full = np.hstack([ext_full[:MAX_EXT - 1], np.array([0])])
                    sketch_end = np.where(pixel_full == 1)[0]
                    pixel_full = pixel_full[:sketch_end[MAX_BOX - 1] + 1]
                    pixel_full = np.hstack([pixel_full, np.array([0])])
                    coord_full = coord_full[:sketch_end[MAX_BOX - 1] + 1, :]
                    coord_full = np.vstack([coord_full, np.array([[0, 0]])])
                    num_se = MAX_BOX
                    # 将数据处理到5步之内

                if len(pixel_full) > MAX_CAD:
                    continue
                # Pad data
                pixels, sketch_mask = self.pad_pixel(pixel_full)
                coords = self.pad_coord(coord_full)
                exts, ext_mask = self.pad_ext(ext_full)

                vec_data = {}
                vec_data['pixel'] = pixels
                vec_data['coord'] = coords
                vec_data['ext'] = exts
                vec_data['sketch_mask'] = sketch_mask
                vec_data['ext_mask'] = ext_mask
                vec_data['num_se'] = num_se
                vec_data['cad'] = cad
                vec_data['pcd_name'] = solid_uid
                self.data.append(vec_data)

        # with open('data/invalid_cad_norm_ours_align.txt', 'w') as f:
        #     f.writelines(invalid_solid_uid)
        self.invalid_solid_uid_pth = invalid_solid_uid_pth
        print(f'CADData Post-Filter: {len(self.data)}, Keep Ratio: {100*len(self.data)/len(cads):.2f}%')
        print(f'CADData accept Code file path {solid_path}.')
        if pre_fps_pcd_pth is not None:
            print(f'CADData loads pre-saved pcd furtherest point sampling.')


    def param2pix_par(self, cmd_seq, param_seq, ext_seq):
        pixel_full = []
        coord_full = []
        ext_full = []

        for cmd, param, ext in zip(cmd_seq, param_seq, ext_seq):
            # Extrude
            ext_full.append(ext)
            ext_full.append(np.array([-1]))  # Add -1 for normal cad

            # Sketch
            coords = []
            pixels = []
            for cc, pp in zip(cmd, param):
                if cc == 6: # circle 
                    coords.append(pp[0:2])
                    coords.append(pp[2:4])
                    coords.append(pp[4:6])
                    coords.append(pp[6:8])
                    coords.append(np.array([-1,-1]))
                elif cc == 5: # arc
                    coords.append(pp[0:2])
                    coords.append(pp[2:4])
                    coords.append(np.array([-1,-1]))
                elif cc == 4: # line
                    coords.append(pp[0:2])
                    coords.append(np.array([-1,-1]))
                elif cc == 3: # EoL 
                    coords.append(np.array([-2,-2]))
                elif cc == 2: # EoF 
                    coords.append(np.array([-3,-3]))
                elif cc == 1: # EoS 
                    coords.append(np.array([-4,-4]))

            for xy in coords:
                if xy[0] < 0: 
                    pixels.append(xy[0])
                else:
                    pixels.append(xy[1]*(2**CAD_BIT)+xy[0])

            pixel_full.append(pixels)
            coord_full.append(coords)

        ext_full.append(np.array([-2]))
        coord_full.append(np.array([-5,-5]))
        pixel_full += [-5]        
        
        ext_full = np.hstack(ext_full) + EXT_PAD
        coord_full = np.vstack(coord_full) + SKETCH_PAD
        pixel_full = np.hstack(pixel_full) + SKETCH_PAD
        
        return pixel_full, coord_full, ext_full
        

    def param2pix(self, cad):
        pixel_full = []
        coord_full = []
        ext_full = []

        for cmd, param, ext in zip(cad['cad_cmd'], cad['cad_param'], cad['cad_ext']):
            # Extrude
            ext_full.append(ext)
            ext_full.append(np.array([-1]))  # Add -1 for normal cad

            # Sketch
            coords = []
            pixels = []
            for cc, pp in zip(cmd, param):
                if cc == 6: # circle 
                    coords.append(pp[0:2])
                    coords.append(pp[2:4])
                    coords.append(pp[4:6])
                    coords.append(pp[6:8])
                    coords.append(np.array([-1,-1]))
                elif cc == 5: # arc
                    coords.append(pp[0:2])
                    coords.append(pp[2:4])
                    coords.append(np.array([-1,-1]))
                elif cc == 4: # line
                    coords.append(pp[0:2])
                    coords.append(np.array([-1,-1]))
                elif cc == 3: # EoL 
                    coords.append(np.array([-2,-2]))
                elif cc == 2: # EoF 
                    coords.append(np.array([-3,-3]))
                elif cc == 1: # EoS 
                    coords.append(np.array([-4,-4]))

            for xy in coords:
                if xy[0] < 0: 
                    pixels.append(xy[0])
                else:
                    pixels.append(xy[1]*(2**CAD_BIT)+xy[0])

            pixel_full.append(pixels)
            coord_full.append(coords)

        ext_full.append(np.array([-2]))
        coord_full.append(np.array([-5,-5]))
        pixel_full += [-5]        
        
        ext_full = np.hstack(ext_full) + EXT_PAD
        coord_full = np.vstack(coord_full) + SKETCH_PAD
        pixel_full = np.hstack(pixel_full) + SKETCH_PAD
        
        return pixel_full, coord_full, ext_full
  

    def pad_pixel(self, tokens):
        keys = np.ones(len(tokens))
        padding = np.zeros((MAX_CAD-len(tokens))).astype(int)  
        seq_mask = 1-np.concatenate([keys, padding]) == 1   
        tokens = np.concatenate([tokens, padding], axis=0)
        return tokens, seq_mask


    def pad_coord(self, tokens):
        padding = np.zeros((MAX_CAD-len(tokens),2)).astype(int)  
        tokens = np.concatenate([tokens, padding], axis=0)
        return tokens


    def pad_code(self, total_code):
        keys = np.ones(len(total_code))
        padding = np.zeros(MAX_CODE-len(total_code)).astype(int)  
        total_code = np.concatenate([total_code, padding], axis=0)
        seq_mask = 1-np.concatenate([keys, padding]) == 1   
        return total_code, seq_mask


    def pad_ext(self, tokens, total_len=MAX_EXT):
        keys = np.ones(len(tokens))
        padding = np.zeros((total_len-len(tokens))).astype(int)
        seq_mask = 1-np.concatenate([keys, padding]) == 1   
        tokens = np.concatenate([tokens, padding], axis=0)
        return tokens, seq_mask

       
    def __len__(self):
        return len(self.data)


    def __getitem__(self, index):
        vec_data = self.data[index]
        sketch_mask = vec_data['sketch_mask'] # sketch_mask是pixel对应的mask
        exts = vec_data['ext']
        ext_mask = vec_data['ext_mask']
        pixels = vec_data['pixel'] # pixel是coord展开成一维
        coords = vec_data['coord']
        cad_name = vec_data['pcd_name']

        if self.mode in ['uncond', 'single', 'single_debug', 'NLL_test_HNC']: # unconditional
            # XY augmentation
            aug_xys = []
            for xy in vec_data['coord']:
                if xy[0] < SKETCH_PAD:
                    aug_xys.append(xy-SKETCH_PAD)  # special END tokens
                else:
                    new_xy = xy - SKETCH_PAD 
                    new_xy[0] = new_xy[0] + random.randint(-AUG_RANGE, +AUG_RANGE)
                    new_xy[1] = new_xy[1] + random.randint(-AUG_RANGE, +AUG_RANGE) 
                    new_xy = np.clip(new_xy, a_min=0, a_max=2**CAD_BIT-1)         
                    aug_xys.append(new_xy)
            coords_aug = np.vstack(aug_xys) + SKETCH_PAD
            
            # PIX augmentation
            aug_pix = []
            for xy in aug_xys:
                if xy[0] >= 0 and xy[1] >= 0:
                    aug_pix.append(xy[1]*(2**CAD_BIT)+xy[0])
                else:
                    aug_pix.append(xy[0])
            pixels_aug = np.hstack(aug_pix) + SKETCH_PAD

            pixels_aug, _ = self.pad_pixel(pixels_aug)
            coords_aug = self.pad_coord(coords_aug)

            # point cloud full
            num_token = len(vec_data['cad']['cad_cmd'])
            pcd_full_step = '000' + str(num_token - 1)
            pcd_full_name = vec_data['pcd_name'] + '/' + pcd_full_step[-3:]

            # 获取CAD shape的完整点云 (pcd_full)
            if self.pre_fps_pcd is not None:
                # 注意pre_fps_pcd和正常的点云pcd_data step索引不一致, 其中pcd_fps_pcd中的pcd_full是000
                pcd_name = self.data[index]['pcd_name']
                key = pcd_name + '_' + '000'
                value = self.pre_fps_pcd[key]
                center, neighbor = self.pre_fps_pcd_center[value, ...], \
                                    self.pre_fps_pcd_nei[value, ...]
                center = center[:, np.newaxis, :]
                if self.random_pcd_mask > 0:
                    picked = np.random.choice(center.shape[0], size=self.random_pcd_mask, replace=False)
                    center, neighbor = center[picked], neighbor[picked]
                pcd_full = np.concatenate([center, neighbor], axis=1)
            else:
                # pcd_data中的pcd_full是last step (e.g. 5步构建的CAD shape，pcd_full是004)
                key = pcd_full_name.replace('/', '_')
                value = self.pcd_data[key]
                pcd_full = self.pcd[value, ...]

            if self.invalid_solid_uid_pth is not None:
                code = vec_data['code']
                code_mask = vec_data['code_mask']
            else:
                code, code_mask = np.ones_like(exts), np.ones_like(ext_mask)

            return pixels, coords, sketch_mask, pixels_aug, coords_aug,\
                   exts, ext_mask, code, code_mask, pcd_full.astype(np.float32), cad_name

        else:  # conditional
            raise NotImplementedError



class CADTestData(CADData):
    def __init__(self, cad_path, pcd_path, solid_path, profile_path, loop_path,
                 mode='uncond', step=0, is_training=False, start_idx=-1, end_idx=-1, with_code=False):
        """
        :param step: 提供step之前的command作为条件，也就是从第step步开始生成
        相比于CADData，只是多了一步根据step筛选数据的操作。
        with_code为false时，不返回code，因为TEST_Data没有对应的codebook
        with_code问true时，返回code，这是因为验证数据用的是train subset中没有参与训练的部分，因此包含code
        """
        super().__init__(cad_path, pcd_path, solid_path, profile_path, loop_path,
                 mode, is_training, start_idx, end_idx)
        post_data = []
        for item in self.data:
            num_se = item['num_se']
            if num_se < step + 1 or num_se > MAX_BOX: continue  # 根据step动态调整
            post_data.append(item)

        print(f'CADTestData Post-Filter: {len(post_data)}, Keep Ratio: {100 * len(post_data) / len(self.data):.2f}%')
        self.step = step
        self.data = post_data
        self.with_code = with_code


    def __getitem__(self, index):
        data = super().__getitem__(index)

        if self.mode in ['uncond', 'single']:  # unconditional
            # 增加了是否返回code的功能;
            if self.with_code:
                return data
            else:
                pixels, coords, sketch_mask, pixels_aug, coords_aug, \
                exts, ext_mask, code, code_mask, pcd_full, cad_name = data
                return pixels, coords, sketch_mask, pixels_aug, coords_aug, \
                exts, ext_mask, pcd_full, cad_name

        else:  # conditional
            raise NotImplementedError



class CAD_OBJ2ALIGED_STEP(CADData):
    # 用于stl数据处理的data_transform/data_aligned_obj2step.py的数据集，为了产生和sequence对齐的step文件
    def __init__(
            self, cad_path, pcd_path, solid_path, profile_path,
            loop_path, mode, is_training=True, start_idx=-1, end_idx=-1, pre_fps_pcd_pth=None,
            random_pcd_mask=MAX_PCD, invalid_solid_uid_pth='data/invalid_cad_norm_ours_align.txt'
    ):
        super().__init__(
            cad_path, pcd_path, solid_path, profile_path, loop_path, mode,
            is_training, start_idx, end_idx, pre_fps_pcd_pth,
            random_pcd_mask, invalid_solid_uid_pth
        )


    def __getitem__(self, index):
        vec_data = self.data[index]
        sketch_mask = vec_data['sketch_mask'] # sketch_mask是pixel对应的mask
        # code = vec_data['code']
        # code_mask = vec_data['code_mask']
        exts = vec_data['ext']
        ext_mask = vec_data['ext_mask']
        pixels = vec_data['pixel'] # pixel是coord展开成一维
        coords = vec_data['coord']

        if self.mode in ['uncond', 'single', 'single_debug']: # unconditional
            return pixels, coords, sketch_mask, exts, ext_mask, vec_data['pcd_name']



if __name__ == "__main__":
    # parser = argparse.ArgumentParser()
    # parser.add_argument("--solid_code", type=str, required=True, help='Extracted solid codes')
    # parser.add_argument("--profile_code", type=str, required=True, help='Extracted profile codes')
    # parser.add_argument("--loop_code", type=str, required=True, help='Extracted loop codes')
    # args = parser.parse_args()
    #
    # dataset = CADData(CAD_TRAIN_PATH, CAD_PCD_PATH,
    #         args.solid_code, args.profile_code, args.loop_code,
    #         mode='cond', is_training=True)
    #
    # for data in dataset:
    #     pass
    # print()
    with open(CAD_VAL_PATH, 'rb') as f:
        cad_data = pickle.load(f)

    cad_names = []
    for data in cad_data:
        cad_name = data['name'].split('/')[-1]
        cad_names.append(cad_name)

    with open('/data1/ybc2021/Projects/Work3/data/Point2Cyl_notincluded.txt', 'r') as f:
        not_indluded = f.readlines()[0]
        not_indludeds = not_indluded[1:-1].split(', ')
    final = []
    for n in not_indludeds:
        final.append(n[1:-1])

    intersec = list(set(cad_names).intersection(set(final)))
    print()
