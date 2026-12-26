"""Shared causal frame sampling for training, video inference and annotation."""
from operator import index


def causal_indices(frame,length,stride=1):
    frame,length,stride=index(frame),index(length),index(stride)
    if frame<0 or length<1 or stride<1:raise ValueError('Invalid causal window')
    return [max(0,frame-offset*stride) for offset in range(length-1,-1,-1)]
