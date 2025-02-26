import numpy as np
from scipy.optimize import linear_sum_assignment

def brute_force_permutation(D_ij):
    from itertools import permutations
    ndim = D_ij.shape[0]
    seq = range(ndim)
    trace_list = []
    perm_list = []
    for perm in permutations(seq):
        perm_arr = np.array(perm)
        P = np.eye(ndim)[:, perm]
        trace = np.trace(P@D_ij)
        trace_list.append(trace)
        perm_list.append(perm)

    perm_arr = np.array(perm_list)
    trace_arr = np.array(trace_list)

    idx_min = np.argmin(trace_arr)
    sidx = perm_arr[idx_min]
    
    return sidx, perm_arr, trace_arr


def test_simple():
    O_ij = np.array([[0.1, 0.5, 0.4], [0.6, 0.3, 0.1], [0.15, 0.6, 0.25]])
    sref = np.array([2, 0, 1])
    D_ij = 1. - O_ij
    sidx_bf, _, _ = brute_force_permutation(D_ij)
    sidx = linear_sum_assignment(D_ij)[1]
    assert np.allclose(sidx_bf, sref)
    assert np.allclose(sidx, sidx_bf)

def test_random():
    nsample = 100
    ndim = 5
    np.random.seed(124567)

    for nn, O_ij in enumerate(np.random.uniform(0., 1., size=(nsample,ndim,ndim))):
        if nn%10 == 0:
            print(nn)
        D_ij = 1. - O_ij
        sidx = linear_sum_assignment(D_ij)[1]
        sidx_bf, perms, traces = brute_force_permutation(D_ij)
        assert np.allclose(sidx, sidx_bf)
