import numpy as np
from scipy.optimize import linear_sum_assignment


def euler_rotation_matrix(phi, psi, chi, ndim, ii, jj):
    # E(i,j)_kk = 1, k=1,...,ndim, k != i,j
    # E(i,j)_ii = cos phi exp(i psi)
    # E(i,j)_ij = sin phi exp(i chi)
    # E(i,j)_ji = - sin phi exp(- i chi)
    # E(i,j)_jj = cos phi exp(- i psi)
    E = np.eye(ndim, dtype=complex)
    cphi = np.cos(phi)
    sphi = np.sin(phi)
    epsi = np.exp(1.j * psi)
    echi = np.exp(1.j * chi)
    E[ii, ii] = cphi * epsi
    E[ii, jj] = sphi * echi
    E[jj, ii] = - sphi * echi.conj()
    E[jj, jj] = cphi * epsi.conj()

    return E


def is_unitary(U):
    I = U @ U.T.conj()
    return np.allclose(I, np.eye(ndim, dtype=complex))


def generate_permutation(ndim):
    seq = np.arange(ndim)
    np.random.shuffle(seq)
    return np.eye(ndim)[:, seq], np.argsort(seq)


def generate_unitary(ndim, nrot=None):
    if nrot is None:
        nrot = ndim

    phi = np.random.uniform(0, np.pi / 2, size=nrot)
    psi = np.random.uniform(0, 2.0 * np.pi, size=nrot)
    chi = np.random.uniform(0, 2.0 * np.pi, size=nrot)
    iiL = np.random.randint(0, ndim, nrot)
    jjL = (iiL + np.random.randint(1, ndim, nrot)) % ndim

    for nn, (ph, ps, ch, ii, jj) in enumerate(zip(phi, psi, chi, iiL, jjL)):
        if nn == 0:
            U = euler_rotation_matrix(ph, ps, ch, ndim, ii, jj)
        else:
            R = euler_rotation_matrix(ph, ps, ch, ndim, ii, jj)
            U = R @ U

    assert is_unitary(U)
    return U


def generate_overlap(ndim, noise=0.1):
    """
        generate overlap matrix which is randomly permuted
        has some noise added
        and can be rotated by a random unitary matrix
    """
    P, seq = generate_permutation(ndim)
    # create overlap
    # permuate and add some noise
    O = P + np.random.normal(scale=noise, size=(ndim, ndim))
    # rotate by unitary matrix
    U = generate_unitary(ndim)
    Or = U @ O
    return Or, O, seq


def maximize_overlap(O_ij):
    M_ij = 1. - np.abs(O_ij)

    # compute the permuation P which maximizes metric M_ij
    _, col_ind = linear_sum_assignment(M_ij)

    return col_ind


np.random.seed(123457)
ndim = 100
nsample = 5

for nn in range(nsample):
    Or, O, seq = generate_overlap(ndim)
    col_ind = maximize_overlap(O)
    col_ind_r = maximize_overlap(Or)
    print(nn, np.allclose(seq, col_ind), np.allclose(seq, col_ind_r))
