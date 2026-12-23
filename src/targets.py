"""Binary thesis reference targets; unknown/conflicting support stays ignored."""
import numpy as np


def group_target(value):
    return {'Areal Dapat Ditanam':1,'Areal Tidak Dapat Ditanam':0}.get(value,-1)


def combine_targets(positive, negative, valid):
    y=np.full(positive.shape,-1,dtype='int8')
    y[valid & positive & ~negative]=1
    y[valid & negative & ~positive]=0
    return y
