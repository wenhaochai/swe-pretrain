"""Final norm gain at half of ln(vocab) / sqrt(hidden); nothing else changes."""
import math


def init_weights(model, cfg, seed):
    del seed
    model.norm.data.fill_(0.5 * math.log(float(cfg["vocab"])) / math.sqrt(float(cfg["hidden"])))
