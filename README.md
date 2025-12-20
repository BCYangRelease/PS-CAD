### Pre-requisite
- **Download CAD commands and DeepCAD data split:** [here](https://drive.google.com/drive/folders/1ctHdi5dCL9sNQzWffohLLl0kELX2rxHH?usp=drive_link)

### Training
- **Training data preparation:**
  > python src_pscad/data/cmd_processing.py --output data_complete/cad_ours --training_folder data_training
  

- **Download pretrained point cloud encoder:** [here](https://drive.google.com/drive/folders/1GaghSkZN-egVaA-eLmVvSpDMjl9JNUge?usp=drive_link), including:
  - Point-MAE.pth


- **Training:**

    > python src_pscad/reconstruction/train_extrude_ssr.py --config src_pscad/model/encoder_config.yaml 
  --exp_name pretrained --start_idx -1 --end_idx -1 --mode single --num_workers 12

    > python src_pscad/reconstruction/train_sketch_ssr.py --config src_pscad/model/encoder_config.yaml 
  --exp_name pretrained --start_idx -1 --end_idx -1 --mode single --num_workers 12
    
    > python src_pscad/reconstruction/train_boolean_ssr.py --config src_pscad/model/encoder_config.yaml 
  --exp_name pretrained --start_idx -1 --end_idx -1 --mode single --num_workers 8



### Evaluation
- **Download checkpoints** [here](https://drive.google.com/drive/folders/1GaghSkZN-egVaA-eLmVvSpDMjl9JNUge?usp=drive_link), including:
  - checkpoint_extrude_{epoch}.pt; 
  - checkpoint_sketch_{epoch}.pt; 
  - checkpoint_boolean_{epoch}.pt)


- **Inference:**
    > python src_pscad/inference.py --config src_pscad/model/encoder_config.yaml --weight proj_log/pretrained --input data_complete/cad_ours 
    --output result/pretrained_single --mode single
  

- **Evaluation:**
    > python src_pscad/evaluation/test_evaluation.py --pred_folder result/pretrained --gt_folder data_complete/cad_ours --scale

