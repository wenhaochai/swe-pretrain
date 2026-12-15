import sap
import up


def init_weights(model, cfg, seed):
    # Union of two 300m-confirmed singles on disjoint tensors; each file is byte-identical to its scored source.
    sap.init_weights(model, cfg, seed)
    up.init_weights(model, cfg, seed)
