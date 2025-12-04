###############
# Data Config #
###############
CAD_BIT = 6
EXT_SEQ=11
MAX_BOX=5
MAX_EXT = MAX_BOX*EXT_SEQ+1
MAX_SKETCH = 70  # 模型训练sketch时，设置的单步sketch长度上限;
SKETCH_R = 1
EXTRUDE_R = 1
BBOX_RANGE = 1
CUBOID_RANGE = 1
MAX_CAD = 200
MAX_CODE = 35
SKETCH_PAD = 5
EXT_PAD = 2
CODE_PAD = 4
AUG_RANGE = 2
MAX_PCD = 320  # point cloud编码的pcd patch数
PCD_SAMPLE_POINTS = 8192

# NOTE: (deprecated) related data path for training and validation
CAD_TRAIN_ALL_PTH = 'data/HNC_cad_data/model/train.pkl'
CAD_TRAIN_PATH = 'data/HNC_cad_data/model/train_deduplicate.pkl'
CAD_PCD_PATH = 'data/Work3_debug/pc_cad_3_train.h5'  # pcd with shape name
CAD_PRE_FPS_PATH = 'data/Work3_debug/stage0_pcd_retain_fps_train.h5'  # pcd retain pre sampling with shape name,
CAD_NOISE_PATH = 'data/Work3_debug/pcd_plane_train.h5'  # ransac plane from pcd
CAD_PLANE_PATH = 'data/Work3_debug/ext_normal_train.h5'  # plane param, plane center and normal
EXT_PLANE_PATH = 'data/Work3_debug/pcd_plane_train.h5'  # sample of extrude gt plane

# NOTE: (partial deprecated) 依据HNC-CAD-Data train_deduplicate.pkl维护的数据集；modeling operation使用该版本数据集
# whole, all data are concatenated as a ndarray, load slow, so with fewer IO during training.
WHOLE_CAD_PCD_PATH = 'data_incomplete/whole_pc_cad_3_pre_rps_train.h5'  # pcd pre sampling with shape name
WHOLE_CAD_PRE_FPS_PATH = 'data_incomplete/whole_stage0_pcd_retain_fps_train.h5'  # pcd retain pre sampling with shape name
WHOLE_CAD_NOISE_PATH = 'data_incomplete/whole_pcd_plane_train.h5'   # ransac plane from pcd, now serve as augmented noise
WHOLE_CAD_PLANE_PATH = 'data_incomplete/whole_ext_normal_train.h5'  # plane param, plane center and normal
WHOLE_CAD_COMBINATION_OP_PATH = 'data_complete/whole_boolean.h5'  # 训练feature combination operation的数据，配合WHOLE_CAD_PCD_PATH一起使用;
WHOLE_EXT_PLANE_PATH = 'data_incomplete/whole_ext_plane_train.h5'   # sample of extrude gt plane
WHOLE_PROMPT_SAMPLE_PATH = 'data_incomplete/whole_stage2_prompt_train.h5'  # ransac plane with the extrude sequence, label
WHOLE_RETAIN_LABEL_PATH = 'data_incomplete/whole_stage1_retain_label.h5'
DEBUG_PROMPT_SAMPLE_PATH = 'data_incomplete/debug_stage2_prompt_train.h5'  # fast debug prompt sample

CAD_VAL_PATH = 'data/HNC_cad_data/model/val.pkl'
CAD_TEST_PATH = 'data/HNC_cad_data/model/test.pkl'
CAD_PCD_PATH_TEST_EVAL = 'data/Work3_debug/pc_cad_3_test.h5'
CAD_PRE_FPS_PATH_TEST_EVAL = 'data/Work3_debug/gt_plane_pc_cad_3_test.h5'

# NOTE: 依据HNC-CAD-Data train.pkl + val.pkl + test.pkl，维护一个完整的数据集，extrude/sketch reconstruction/ segmentation
#  利用该版本数据
C_CAD_ALL_PTH = 'data/HNC_cad_data/model/all_processed.pkl'
C_CAD_PCD_PATH = ''  # awaiting
C_WHOLE_CAD_PCD_PATH = 'data_complete/whole_pcd_rps.h5'  # pcd pre sampling with shape name

C_EXT_PLANE_PATH = 'data_complete/ext_plane.h5'  # sample of extrude gt plane
C_WHOLE_EXT_PLANE_PATH = 'data_complete/whole_ext_plane.h5'   # sample of extrude gt plane
C_WHOLE_NOISY_EXT_PLANE_PATH = 'data_complete/whole_ext_plane_noisy.h5'   # sample of extrude gt plane (noisy version)

C_WHOLE_RETAIN_LABEL_PATH = 'data_complete/whole_retain_label.h5'  # 比较粗糙的pcd retain label，可能导致001及后续步骤效果不好
C_WHOLE_RETAIN_LABEL_FINE_PATH = 'data_complete/whole_retain_label_80_25e-5.h5' # 比较细致的pcd retain label；
C_WHOLE_RETAIN_LABEL_FINE_1_PATH = 'data_complete/whole_retain_label_80_20e-5.h5' # 比较细致的pcd retain label；

# C_INVALID_CAD_PCD_PATH = 'data_complete/whole_pcd_rps_invalid_plus_test.txt'  # 包含了C_WRONG_CAD_PCD_PATH的所有文件和Point2Cyl中的test数据，目前已不再使用
C_WRONG_CAD_PCD_PATH = 'data_complete/whole_pcd_rps_invalid.txt'  # 只包含没法采样点云的数据
C_VALID_CAD_PCD_PATH_1 = 'data_complete/whole_pcd_rps_valid_multi_step_singleprob_30.txt'  # 所有合法的多步数据，按照step进行划分
C_DEEPCAD_CAD_PCD_PATH_1 = 'data_complete/whole_pcd_rps_DeepCAD_multi_step_singleprob_30.txt'  # 所有合法的多步数据，按照step进行划分,将DeepCAD中的test set丢掉
C_DEEPCAD_UNION_CAD_PCD_PATH_1 = 'data_complete/whole_pcd_rps_DeepCAD_unionop_step_singleprob_30.txt'  # 所有合法的多步数据中，boolean op 为 union的数据
C_VALID_TEST_PATH = 'data/Point2Cyl_DeepCADSplit/test_filter.txt'