import numpy as np
from gpaw.mom import hungarian_algorithm
from gpaw.munkres import Munkres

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


def convert_indexes(indexes):
    indexes = np.array(indexes)
    sidx_algo = np.array([indexes[ii,1] for ii in np.argsort(indexes[:,0])])
    return sidx_algo

def test_simple():
    O_ij = np.array([[0.1, 0.5, 0.4], [0.6, 0.3, 0.1], [0.15, 0.6, 0.25]])
    sref = np.array([2, 0, 1])
    D_ij = 1. - O_ij
    sidx_bf, _, _ = brute_force_permutation(D_ij)
    sidx = hungarian_algorithm(D_ij)
    #state = HungarianAlg(D_ij)
    #state.solve() 
    #sidx_algo = state.solution
    m = Munkres()
    sidx_algo = convert_indexes(m.compute(D_ij))
    print(sidx_bf, sidx_algo)
    #assert np.allclose(sidx_bf, sref)
    #assert np.allclose(sidx, sidx_bf)

def test_random():
    nsample = 100
    ndim = 5
    np.random.seed(124567)

    m = Munkres()
    failed = 0
    for nn, O_ij in enumerate(np.random.uniform(0., 1., size=(nsample,ndim,ndim))):
        if nn%10 == 0:
            print(nn)
        D_ij = 1. - O_ij
        sidx = hungarian_algorithm(D_ij)
        sidx_algo = convert_indexes(m.compute(D_ij))
        sidx_bf, perms, traces = brute_force_permutation(D_ij)
        if not np.allclose(sidx_algo, sidx_bf):
            failed += 1
            print('====== sidx=', sidx_algo, 'sidx_bf=', sidx_bf)
            for p, t in zip(perms, traces):
                print(p,t)
    print('failed=', failed)
        #assert np.allclose(sidx, sidx_bf)

#test_simple()
test_random()
