import os
import argparse
import torch
from networks.vnet import VNet
from test_utils import test_all_case
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, default='LA', help='name of dataset')
parser.add_argument('--root_path', type=str, default='../dataset/LA/Flods/', help='Name of Experiment')
parser.add_argument('--model', type=str,  default="SEMI_PLC", help='model_name')
parser.add_argument('--gpu', type=str,  default='0', help='GPU to use')
parser.add_argument('--labeled_idxs', type=int, default=16, help='labeled_numbers')
parser.add_argument('--test_iterations', type=int,  default=15000, help='maximum epoch number to train')
FLAGS = parser.parse_args()

os.environ['CUDA_VISIBLE_DEVICES'] = FLAGS.gpu
snapshot_path = "../model/our/{}_{}_{}_labeled/".format(FLAGS.dataset, FLAGS.model, FLAGS.labeled_idxs)
test_save_path = "../model/our/{}_{}_{}_labeled/predictions/".format(FLAGS.dataset, FLAGS.model, FLAGS.labeled_idxs)
if not os.path.exists(test_save_path):
    os.makedirs(test_save_path)

num_classes = 2

if FLAGS.dataset == "LA":
    patch_size = (112, 112, 80)
    stride_xy=18
    stride_z=4
elif FLAGS.dataset == "Pancreas":
    patch_size = (96, 96, 96)
    stride_xy=16
    stride_z=16
elif FLAGS.dataset == "brats19":
    patch_size = (96, 96, 96)
    stride_xy=64
    stride_z=64

if FLAGS.dataset == 'LA':
    root_path = '../dataset/LA/Flods/'
    with open(root_path + 'test.list', 'r') as f:
        image_list = f.readlines()
    image_list = [root_path +item.replace('\n', '')+"/mri_norm2.h5" for item in image_list]
elif FLAGS.dataset == 'Pancreas':
    root_path = '../dataset/Pancreas/Flods/'
    with open(root_path + 'test.list', 'r') as f:
        image_list = f.readlines()
    image_list = [root_path +item.replace('\n', '') for item in image_list]
elif FLAGS.dataset == 'brats19':
    root_path = '../dataset/brats19/Flods/'
    with open(root_path + 'test.list', 'r') as f:
        image_list = f.readlines()
    image_list = [root_path +item.replace('\n', '')+".h5" for item in image_list]
    
def test_calculate_metric(epoch_num):
    vnet   = VNet(n_channels=1, n_classes=num_classes, normalization='batchnorm', has_dropout=False, up_type=0).cuda()
    v_save_mode_path = os.path.join(snapshot_path, '{}_best_model.pth'.format(FLAGS.model))
    vnet.load_state_dict(torch.load(v_save_mode_path))
    print("init weight from {}".format(v_save_mode_path))
    vnet.eval()

    avg_metric = test_all_case('vnet', 1, vnet, image_list, num_classes=num_classes,
                 patch_size=patch_size, stride_xy=stride_xy, stride_z=stride_z,
                 save_result=True, test_save_path=test_save_path)

    return avg_metric

if __name__ == '__main__':
    iters = FLAGS.test_iterations
    print("testing " + FLAGS.dataset + " dataset" )
    metric = test_calculate_metric(iters)
    np.savetxt(test_save_path + '.txt', metric, fmt='%.8f')