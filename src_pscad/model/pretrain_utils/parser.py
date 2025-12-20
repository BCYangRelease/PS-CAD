import os
import argparse
from pathlib import Path

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--config', 
        type = str, 
        help = 'yaml config file for load pretrained model',
        required=True
    )
    parser.add_argument('--weight', type=str, default='', help='finetune used ckpt folder.')
    parser.add_argument('--num_workers', type=int, default=6)
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument("--epoch_resume", type=int, default=0, help='epoch resume of checkpoint.')
    parser.add_argument(
        '--deterministic',
        action='store_true',
        help='whether to set deterministic options for CUDNN backend.')
    # some args
    parser.add_argument(
        '--exp_name', type = str, default='placeholder',
        help='experiment name, output folder to save the data'
    )
    parser.add_argument(
        '--mode', choices=['uncond', 'single'], default='uncond', help='dataset initial mode.'
    )
    parser.add_argument("--start_idx", type=int, default=-1)
    parser.add_argument("--end_idx", type=int, default=-1)
    parser.add_argument("--result_root", type=str, default='./proj_log',
                        help='Where to save the result model.')
    parser.add_argument("--pcd_cluster", type=int, default=480)
    args = parser.parse_args()

    if args.mode is not None:
        args.exp_name = args.exp_name + '_' +args.mode
    args.output = os.path.join(args.result_root, args.exp_name)
    args.tfboard_path = os.path.join(args.result_root, args.exp_name)
    args.log_name = Path(args.config).stem
    create_experiment_dir(args)
    return args



def create_experiment_dir(args):
    if not os.path.exists(args.output):
        os.makedirs(args.output)
        print('Create experiment path successfully at %s' % args.output)
    if not os.path.exists(args.tfboard_path):
        os.makedirs(args.tfboard_path)
        print('Create TFBoard path successfully at %s' % args.tfboard_path)

