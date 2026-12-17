"""DS-Init as published (Zhang, Titov and Sennrich 2019, arXiv:1908.11365, equation 15, alpha = 1): every weight
matrix of layer l starts 1/sqrt(l) times as large, l = 1 for the first layer."""
import math

import torch.nn as nn


def init_weights(model, cfg, seed):
    for l, layer in enumerate(model.layers, 1):
        for m in layer.modules():
            if isinstance(m, nn.Linear):
                m.weight.mul_(1.0 / math.sqrt(l))
