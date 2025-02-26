import numpy as np
from gpaw.mom import hungarian_algorithm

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
    sidx = hungarian_algorithm(D_ij)
    assert np.allclose(sidx_bf, sref)
    assert np.allclose(sidx, sidx_bf)

def test_random():
    nsample = 10
    ndim = 3
    np.random.seed(124567)

    failed = 0
    for O_ij in np.random.uniform(0., 1., size=(nsample,ndim,ndim)):
        D_ij = 1. - O_ij
        sidx = hungarian_algorithm(D_ij)
        sidx_bf, perms, traces = brute_force_permutation(D_ij)
        if not np.allclose(sidx, sidx_bf):
            failed += 1
            print('====== sidx=', sidx, 'sidx_bf=', sidx_bf)
            for p, t in zip(perms, traces):
                print(p,t)
    print('failed=', failed)
        #assert np.allclose(sidx, sidx_bf)

test_random()
