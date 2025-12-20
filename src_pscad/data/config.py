###############
# Data Config #
###############
CAD_BIT = 6
EXT_SEQ = 11
MAX_BOX = 5
MAX_EXT = MAX_BOX * EXT_SEQ + 1
MAX_SKETCH = 96  # 模型训练sketch时，设置的单步sketch长度上限;
SKETCH_R = 1
EXTRUDE_R = 1
BBOX_RANGE = 1
CUBOID_RANGE = 1
MAX_CAD = 200
SKETCH_PAD = 5
EXT_PAD = 2
AUG_RANGE = 1
MAX_PCD = 320  # point cloud编码的pcd patch数
MMAX_PCD = 480  # random sampling的总数
PCD_SAMPLE_POINTS = 8192



############################
# PATH Config (Given file) #
############################
DATA_SPLIT_PATH = 'data_training/DeepCAD_split.json'
CAD_CMD_PATH = 'data_training/DeepCAD_cad_cmd.pkl'



###################################
# PATH Config (self-construction) #
###################################
CAD_PCD_PATH = 'data_training/DeepCAD_pcd_rps.h5'
CAD_EXTPCD_PATH = 'data_training/DeepCAD_boolean_extpcd_rps.h5'
NOISY_EXT_PLANE_PATH = 'data_training/DeepCAD_noisy_extrude_plane.h5'
PCD_REF_LABEL_PATH = 'data_training/DeepCAD_pcd_ref_label_80_25e-4.h5'
CAD_ALL_TRAIN_PATH = 'data_training/(all) DeepCAD_training_list_v2.txt'
BOOLEAN_ALL_TRAIN_PATH = 'data_training/(all) Boolean_training_list_v2.txt'
