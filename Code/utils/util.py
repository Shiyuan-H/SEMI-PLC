# Copyright (c) 2017-present, Facebook, Inc.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
import os
import pickle
import torch.nn.functional as F
import numpy as np
import torch
from torch.utils.data.sampler import Sampler

import networks


def load_model(path):
    """Loads model and return it without DataParallel table."""
    if os.path.isfile(path):
        print("=> loading checkpoint '{}'".format(path))
        checkpoint = torch.load(path)

        # size of the top layer
        N = checkpoint['state_dict']['top_layer.bias'].size()

        # build skeleton of the model
        sob = 'sobel.0.weight' in checkpoint['state_dict'].keys()
        model = models.__dict__[checkpoint['arch']](sobel=sob, out=int(N[0]))

        # deal with a dataparallel table
        def rename_key(key):
            if not 'module' in key:
                return key
            return ''.join(key.split('.module'))

        checkpoint['state_dict'] = {rename_key(key): val
                                    for key, val
                                    in checkpoint['state_dict'].items()}

        # load weights
        model.load_state_dict(checkpoint['state_dict'])
        print("Loaded")
    else:
        model = None
        print("=> no checkpoint found at '{}'".format(path))
    return model


class UnifLabelSampler(Sampler):
    """Samples elements uniformely accross pseudolabels.
        Args:
            N (int): size of returned iterator.
            images_lists: dict of key (target), value (list of data with this target)
    """

    def __init__(self, N, images_lists):
        self.N = N
        self.images_lists = images_lists
        self.indexes = self.generate_indexes_epoch()

    def generate_indexes_epoch(self):
        size_per_pseudolabel = int(self.N / len(self.images_lists)) + 1
        res = np.zeros(size_per_pseudolabel * len(self.images_lists))

        for i in range(len(self.images_lists)):
            indexes = np.random.choice(
                self.images_lists[i],
                size_per_pseudolabel,
                replace=(len(self.images_lists[i]) <= size_per_pseudolabel)
            )
            res[i * size_per_pseudolabel: (i + 1) * size_per_pseudolabel] = indexes

        np.random.shuffle(res)
        return res[:self.N].astype('int')

    def __iter__(self):
        return iter(self.indexes)

    def __len__(self):
        return self.N


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def learning_rate_decay(optimizer, t, lr_0):
    for param_group in optimizer.param_groups:
        lr = lr_0 / np.sqrt(1 + lr_0 * param_group['weight_decay'] * t)
        param_group['lr'] = lr


class Logger():
    """ Class to update every epoch to keep trace of the results
    Methods:
        - log() log and save
    """

    def __init__(self, path):
        self.path = path
        self.data = []

    def log(self, train_point):
        self.data.append(train_point)
        with open(os.path.join(self.path), 'wb') as fp:
            pickle.dump(self.data, fp, -1)

def randomly_cut_mix_l(img_list, label_list, mask_ratio):
    """
    Cut-mix randomly.
    """
    batch_size, classes, img_x, img_y, img_z = img_list.shape

    new_img_list = torch.zeros(batch_size, classes, img_x, img_y, img_z).cuda()
    new_label_list = torch.zeros(batch_size, img_x, img_y, img_z).cuda()
    patch_pixel_x, patch_pixel_y, patch_pixel_z = int(img_x * mask_ratio), int(img_y * mask_ratio), int(img_z * mask_ratio)

    w = np.random.randint(0, img_x - patch_pixel_x)
    h = np.random.randint(0, img_y - patch_pixel_y)
    z = np.random.randint(0, img_z - patch_pixel_z)
    mask = torch.zeros(img_x, img_y, img_z).cuda()
    mask[w:w + patch_pixel_x, h:h + patch_pixel_y, z:z + patch_pixel_z] = 1

    for i in range(batch_size):
        for j in range(batch_size):
            if i != j:
                img_fg, img_bg = img_list[i], img_list[j]
                label_fg, label_bg = label_list[i], label_list[j]

                foreground_img, background_img = img_fg * mask, img_bg * (1 - mask)
                foreground_label, background_label = label_fg * mask, label_bg * (1 - mask)

                new_img_list[i] = torch.unsqueeze((background_img + foreground_img).float(), 0)
                new_label_list[i] = torch.unsqueeze((background_label + foreground_label), 0)

    return new_img_list, new_label_list.to(int)


def randomly_cut_mix_u(img_list, plabel_list1, plabel_list2, mask_ratio):
    """
    Cut-mix randomly.
    """
    batch_size, classes, img_x, img_y, img_z = img_list.shape

    new_img_list = torch.zeros(batch_size, classes, img_x, img_y, img_z).cuda()
    new_plabel_list1 = torch.zeros(batch_size, img_x, img_y, img_z).cuda()
    new_plabel_list2 = torch.zeros(batch_size, img_x, img_y, img_z).cuda()
    patch_pixel_x, patch_pixel_y, patch_pixel_z = int(img_x * mask_ratio), int(img_y * mask_ratio), int(img_z * mask_ratio)
    
    w = np.random.randint(0, img_x - patch_pixel_x)
    h = np.random.randint(0, img_y - patch_pixel_y)
    z = np.random.randint(0, img_z - patch_pixel_z)
    mask = torch.zeros(img_x, img_y, img_z).cuda()
    mask[w:w + patch_pixel_x, h:h + patch_pixel_y, z:z + patch_pixel_z] = 1

    for i in range(batch_size):
        for j in range(batch_size):
            if i != j:
                img_fg, img_bg = img_list[i], img_list[j]
                plabel1_fg, plabel1_bg = plabel_list1[i], plabel_list1[j]
                plabel2_fg, plabel2_bg = plabel_list2[i], plabel_list2[j]

                foreground_img, background_img = img_fg * mask, img_bg * (1 - mask)
                foreground_plabel1, background_plabel1 = plabel1_fg * mask, plabel1_bg * (1 - mask)
                foreground_plabel2, background_plabel2 = plabel2_fg * mask, plabel2_bg * (1 - mask)

                new_img_list[i] = torch.unsqueeze((background_img + foreground_img).float(), 0)
                new_plabel_list1[i] = torch.unsqueeze((background_plabel1 + foreground_plabel1), 0)
                new_plabel_list2[i] = torch.unsqueeze((background_plabel2 + foreground_plabel2), 0)

    return new_img_list, new_plabel_list1.to(int), new_plabel_list2.to(int)