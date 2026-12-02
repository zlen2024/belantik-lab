"""Experimental entry point, guarded against unsupported PT swap energies and non-invariant CF residuals.

This wrapper is not a training approval; Tier B/C and research gates remain.
"""
from gpu_port.src.pt_cf_gpu import pt_cf_gpu
from gpu_port.src.swap_guard import assert_cf_flip_residual_invariant, assert_swap_residual_shared


def guarded_pt_cf(ladder, k, *args, **kwargs):
    assert_swap_residual_shared(ladder, k)
    assert_cf_flip_residual_invariant(ladder, k)
    return pt_cf_gpu(ladder, k, *args, **kwargs)
