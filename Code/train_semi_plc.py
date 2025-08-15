import os
import sys
from tqdm import tqdm
from tensorboardX import SummaryWriter
import shutil
import argparse
import logging
import time
import random
import numpy as np
import torch
import torch.optim as optim
from torchvision import transforms
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
import test_utils
from torch.utils.data import DataLoader
from networks.vnet import VNet
from skimage.measure import label
from utils import ramps, losses, util
from dataloaders.la_heart import Dataloader, RandomCrop, ToTensor, TwoStreamBatchSampler, RandomRotFlip

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, default='brats19', help='dataset_name')
parser.add_argument('--root_path', type=str, default='../dataset/LA/Flods', help='Name of Experiment')
parser.add_argument('--model', type=str, default="SEMI_PLC", help='model_name')
parser.add_argument('--max_iterations', type=int, default=15000, help='maximum epoch number to train')
parser.add_argument('--batch_size', type=int, default=4, help='batch_size per gpu')
parser.add_argument('--labeled_bs', type=int, default=2, help='labeled_batch_size per gpu')
parser.add_argument('--base_lr', type=float, default=0.01, help='maximum epoch number to train')
parser.add_argument('--deterministic', type=int, default=1, help='whether use deterministic training')
parser.add_argument('--seed', type=int, default=1337, help='random seed')
parser.add_argument('--gpu', type=str, default='0', help='GPU to use')
parser.add_argument('--labeled_idxs', type=int, default=25, help='labeled_numbers')
parser.add_argument('--total_idxs', type=int, default=250, help='total_sample_numbers')
### costs
parser.add_argument('--consistency', type=float, default=1.5, help='consistency')
parser.add_argument('--consistency_rampup', type=float, default=10.0, help='consistency_rampup')
parser.add_argument('--ratio', type=float, default=0.7, help='ratio_rate')

args = parser.parse_args()

train_data_path = args.root_path
snapshot_path = "../model/our/{}_{}_{}_labeled/".format(args.dataset, args.model, args.labeled_idxs)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
batch_size = args.batch_size * len(args.gpu.split(','))
max_iterations = args.max_iterations
base_lr = args.base_lr
labeled_bs = args.labeled_bs

if args.deterministic:
    cudnn.benchmark = False
    cudnn.deterministic = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

num_classes = 2
if args.dataset == "LA":
    patch_size = (112, 112, 80)
elif args.dataset == "Pancreas":
    patch_size = (96, 96, 96)
elif args.dataset == "brats19":
    patch_size = (96, 96, 96)


def get_cut_mask(out, thres=0.5, nms=0):
    probs = F.softmax(out, 1)
    masks = (probs >= thres).type(torch.int64)
    masks = masks[:, 1, :, :].contiguous()
    if nms == 1:
        masks = LargestCC_pancreas(masks)
    return masks


def LargestCC_pancreas(segmentation):
    N = segmentation.shape[0]
    batch_list = []
    for n in range(N):
        n_prob = segmentation[n].detach().cpu().numpy()
        labels = label(n_prob)
        if labels.max() != 0:
            largestCC = labels == np.argmax(np.bincount(labels.flat)[1:]) + 1
        else:
            largestCC = n_prob
        batch_list.append(largestCC)

    return torch.Tensor(np.array(batch_list)).cuda()


def sigmoid_rampup_consistency_weight(epoch):
    return ramps.sigmoid_rampup(epoch, args.consistency_rampup)

def worker_init_fn(worker_id):
    random.seed(args.seed + worker_id)


if __name__ == "__main__":
    ## make logger file
    if not os.path.exists(snapshot_path):
        os.makedirs(snapshot_path)
    if os.path.exists(snapshot_path + '/code'):
        shutil.rmtree(snapshot_path + '/code')
    shutil.copytree('utils', snapshot_path + '/code', shutil.ignore_patterns(['.git', '__pycache__']))

    logging.basicConfig(filename=snapshot_path + "/log.txt", level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))

    model_vnet1 = VNet(n_channels=1, n_classes=num_classes, normalization='batchnorm', has_dropout=True, up_type=0).to(
        device)
    model_vnet2 = VNet(n_channels=1, n_classes=num_classes, normalization='batchnorm', has_dropout=True, up_type=1).to(
        device)

    if args.dataset == "LA":
        db_train = Dataloader(base_dir='../dataset/LA/Flods',
                              split='train',
                              train_flod='train.list',
                              transform=transforms.Compose([
                                  RandomCrop(patch_size),
                                  ToTensor(),
                              ]))
    elif args.dataset == "Pancreas":
        db_train = Dataloader(base_dir='../dataset/Pancreas/Flods',
                              split='train',
                              train_flod='train.list',
                              transform=transforms.Compose([
                                  RandomCrop(patch_size),
                                  ToTensor(),
                              ]))
    elif args.dataset == "brats19":
        db_train = Dataloader(base_dir='../dataset/brats19/Flods',
                              split='train',
                              train_flod='train.list',
                              transform=transforms.Compose([
                                  RandomRotFlip(),
                                  RandomCrop(patch_size),
                                  ToTensor(),
                              ]))

    labeled_idxs = list(range(args.labeled_idxs))
    unlabeled_idxs = list(range(args.labeled_idxs, args.total_idxs))

    batch_sampler = TwoStreamBatchSampler(labeled_idxs, unlabeled_idxs, batch_size, batch_size - labeled_bs)
    trainloader = DataLoader(db_train, batch_sampler=batch_sampler, num_workers=4, pin_memory=True,
                             worker_init_fn=worker_init_fn)
    vnet1_optimizer = optim.SGD(model_vnet1.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)
    vnet2_optimizer = optim.SGD(model_vnet2.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)

    writer = SummaryWriter(snapshot_path + 'log')
    logging.info("{} itertations per epoch".format(len(trainloader)))

    iter_num = 0
    best_dice = 0
    max_epoch = max_iterations // len(trainloader) + 1
    model_vnet1.train()
    model_vnet2.train()

    for epoch_num in tqdm(range(max_epoch), ncols=70, disable=True):
        time1 = time.time()
        for i_batch, sampled_batch in enumerate(trainloader):
            time2 = time.time()
            volume_batch, volume_label = sampled_batch['image'], sampled_batch['label']
            volume_batch, volume_label = volume_batch.cuda(), volume_label.cuda()
            labeled_img = volume_batch[:labeled_bs]
            GT = volume_label[:labeled_bs]
            unlabeled_img = volume_batch[labeled_bs:batch_size]
            ratio = args.ratio

            # Labeled part
            v_l_mixed_img, v_mixed_GT = util.randomly_cut_mix_l(labeled_img, GT, ratio)
            if iter_num % 2 == 0:
                v1_l_output = model_vnet1(labeled_img)
                v2_l_output = model_vnet2(v_l_mixed_img)
                v1_l_soft = F.softmax(v1_l_output, dim=1)
                v2_l_soft = F.softmax(v2_l_output, dim=1)
                v1_l_ce = F.cross_entropy(v1_l_output, GT)
                v1_l_dice = losses.dice_loss(v1_l_soft[:, 1, ...], GT == 1)
                v2_l_ce = F.cross_entropy(v2_l_output, v_mixed_GT)
                v2_l_dice = losses.dice_loss(v2_l_soft[:, 1, ...], v_mixed_GT == 1)
            else:
                v1_l_output = model_vnet1(v_l_mixed_img)
                v2_l_output = model_vnet2(labeled_img)
                v1_l_soft = F.softmax(v1_l_output, dim=1)
                v2_l_soft = F.softmax(v2_l_output, dim=1)
                v1_l_ce = F.cross_entropy(v1_l_output, v_mixed_GT)
                v1_l_dice = losses.dice_loss(v1_l_soft[:, 1, ...], v_mixed_GT == 1)
                v2_l_ce = F.cross_entropy(v2_l_output, GT)
                v2_l_dice = losses.dice_loss(v2_l_soft[:, 1, ...], GT == 1)

            # Unlabeled part
            v1_u_outputs = model_vnet1(unlabeled_img)
            v2_u_outputs = model_vnet2(unlabeled_img)
            v1_PLable = get_cut_mask(v1_u_outputs, nms=1).to(int).detach()
            v2_PLable = get_cut_mask(v2_u_outputs, nms=1).to(int).detach()
            v1_u_ce = F.cross_entropy(v1_u_outputs, v2_PLable)
            v2_u_ce = F.cross_entropy(v2_u_outputs, v1_PLable)

            v_u_mixed_img, v1_u_mixed_Plabel, v2_u_mixed_Plabel = util.randomly_cut_mix_u(unlabeled_img, v1_PLable,
                                                                                          v2_PLable, ratio)
            v1_u_mixed_outputs = model_vnet1(v_u_mixed_img)
            v2_u_mixed_outputs = model_vnet2(v_u_mixed_img)
            v1_u_mixed_ce = F.cross_entropy(v1_u_mixed_outputs, v2_u_mixed_Plabel)
            v2_u_mixed_ce = F.cross_entropy(v2_u_mixed_outputs, v1_u_mixed_Plabel)

            consistency_weight = sigmoid_rampup_consistency_weight(iter_num // 100)
            v1_loss = v1_l_ce + v1_l_dice + consistency_weight * args.consistency * (v1_u_ce + v1_u_mixed_ce)
            v2_loss = v2_l_ce + v2_l_dice + consistency_weight * args.consistency * (v2_u_ce + v2_u_mixed_ce)

            vnet1_optimizer.zero_grad()
            v1_loss.backward()
            vnet1_optimizer.step()
            vnet2_optimizer.zero_grad()
            v2_loss.backward()
            vnet2_optimizer.step()

            # validate model performance
            if iter_num >= 2000 and iter_num % 200 == 0:
                model_vnet1.eval()
                if args.dataset == "LA":
                    v_dice_sample = test_utils.var_all_case(model_vnet1, num_classes=num_classes,
                                                            patch_size=patch_size,
                                                            stride_xy=18, stride_z=4, dataset_name='LA')
                elif args.dataset == "Pancreas":
                    v_dice_sample = test_utils.var_all_case(model_vnet1, num_classes=num_classes,
                                                            patch_size=patch_size,
                                                            stride_xy=16, stride_z=16, dataset_name='Pancreas')
                elif args.dataset == "brats19":
                    v_dice_sample = test_utils.var_all_case(model_vnet1, num_classes=num_classes,
                                                            patch_size=patch_size,
                                                            stride_xy=64, stride_z=64, dataset_name='brats19')

                if v_dice_sample > best_dice:
                    best_dice = v_dice_sample
                    save_best_path = os.path.join(snapshot_path, '{}_best_model.pth'.format(args.model))
                    torch.save(model_vnet1.state_dict(), save_best_path)
                    logging.info("save best model {} to {}".format(iter_num, save_best_path))
                writer.add_scalar('Var_dice/Dice', v_dice_sample, iter_num)
                model_vnet1.train()

            ## change lr
            if iter_num % 2500 == 0 and iter_num != 0:
                lr_ = base_lr * 0.5 ** (iter_num // 2500)
                for param_group in vnet1_optimizer.param_groups:
                    param_group['lr'] = lr_
                for param_group in vnet2_optimizer.param_groups:
                    param_group['lr'] = lr_
            if iter_num >= max_iterations:
                break
            time1 = time.time()
            iter_num = iter_num + 1

    save_mode_path_vnet1 = os.path.join(snapshot_path, 'vnet1_iter_' + str(max_iterations) + '.pth')
    torch.save(model_vnet1.state_dict(), save_mode_path_vnet1)
    logging.info("save model to {}".format(save_mode_path_vnet1))
    writer.close()