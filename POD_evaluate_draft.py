#!/usr/bin/env python3
"""
Challenge 1.2: Compression of 3-D turbulent boundary layer velocity fields

Given 50 volumetric snapshots of the streamwise velocity from a
turbulent boundary layer, compress the data to maximize the
compression ratio and minimize the total compression-reconstruction
time for a target error level.

Classical method: POD

This script performs two steps:

(1) Reads the POD modes and coefficients computed with
    Challenge1_2_POD_train.py
(2) Evaluates the compression-reconstruction performance metrics on
    the test dataset, serving as an example of the expected output
    format and coding structure for submissions to the challenge POC

Datasets, challenge details and submission guidelines are
maintained on the website:
https://fluids-challenge.engin.umich.edu/

1/8/2026, initial version, AST <adrianld@caltech.edu>
(Python port of Challenge1_2_POD_evaluate.m)

Computes RRMSE, compression/decompression times, and compression ratios
for POD truncation levels N on a single 3D variable U [nx x ny x nz x ns],
then saves one example reconstruction.
"""
import os
import time

import h5py
import numpy as np
from scipy.io import savemat


def main():
    sample_idx = 20 - 1  # pick any sample (MATLAB: 20)

    # 1) Load original data and grids
    datafile = 'Challenge1.2_test.h5'
    if not os.path.isfile(datafile):
        raise FileNotFoundError(f'File not found: {datafile}\nStopping script.')
    print(f'Loading data from {datafile}')
    with h5py.File(datafile, 'r') as f:
        # .T reverses the axes so that U has MATLAB's [nx, ny, nz, ns] layout
        U = f['/U'].astype(np.float32)[()].T     # [nx x ny x nz x ns]
        x = f['/x'][()].ravel()                  # [nx]
        y = f['/y'][()].ravel()                  # [ny]
        z = f['/z'][()].ravel()                  # [nz]
    vN = np.array([50, 100, 200, 400])

    nx, ny, nz, ns = U.shape
    NXNYNZ = nx * ny * nz

    # build wall-normal weights
    dy = np.diff(y)
    dy = np.append(dy, dy[-1])
    w = dy.astype(np.float32).reshape(1, ny, 1, 1)

    # flatten snapshots (order='F' reproduces MATLAB's column-major flattening)
    X = U.reshape(NXNYNZ, ns, order='F')         # [nx*ny*nz x ns]
    Xo = U                                       # original 4-D field

    # 2) Setup output arrays
    matdir = 'output'
    os.makedirs(matdir, exist_ok=True)
    n_cases = len(vN)
    rmse = np.zeros(n_cases)
    comp_time = np.zeros(n_cases)
    decomp_time = np.zeros(n_cases)
    comp_ratio = np.zeros(n_cases)

    # 3) Loop over each POD truncation level
    for ii, N in enumerate(vN):
        N = int(N)
        fname = os.path.join(matdir, f'Challenge1_2_POD_N{N}.npz')
        print(f'Loading POD modes: {fname}')
        S = np.load(fname)
        PODmodes = S['PODmodes']                 # [nx x ny x nz x N]
        Xmean = S['Xmean'].astype(np.float32).reshape(-1, 1)  # [nx*ny*nz x 1]

        # compute compression ratio
        comp_ratio[ii] = (NXNYNZ * ns) / (N * ns)

        # center data
        Xc = X - Xmean

        # reshape modes to 2-D
        Phi = PODmodes.reshape(NXNYNZ, N, order='F').astype(np.float32, copy=False)

        # compression
        t0 = time.perf_counter()
        Coefs = Phi.T @ Xc                       # [N x ns]
        comp_time[ii] = time.perf_counter() - t0

        # decompression
        t0 = time.perf_counter()
        Xrec_flat = Phi @ Coefs + Xmean          # [nx*ny*nz x ns]
        decomp_time[ii] = time.perf_counter() - t0

        # reshape back to 4-D
        Xrec = Xrec_flat.reshape(nx, ny, nz, ns, order='F')

        # weighted RRMSE
        E2 = Xrec - Xo
        E2 *= E2
        E2 *= w
        num = E2.sum(dtype=np.float64)
        del E2
        den = ((Xo ** 2) * w).sum(dtype=np.float64)
        rmse[ii] = np.sqrt(num / den)

        print(f'N={N:4d} : RMSE={rmse[ii]:.3e}, t_c={comp_time[ii]:.3f}s, '
              f't_d={decomp_time[ii]:.3f}s, CR={comp_ratio[ii]:.1f}')

    # 4) Save one example reconstruction
    orig_field = np.squeeze(U[:, :, :, sample_idx])
    rec_field = np.squeeze(Xrec[:, :, :, sample_idx])
    var_name = 'U'

    # Mandatory format: Write variables to an HDF5 (.h5) file
    # (stored as [1, n] to match the layout MATLAB's h5create produces for an n x 1 array)
    h5file = os.path.join(matdir, 'Challenge1_2_POD_performance.h5')
    if os.path.isfile(h5file):
        os.remove(h5file)
    with h5py.File(h5file, 'w') as f:
        f.create_dataset('/rmse', data=rmse.reshape(1, -1))
        f.create_dataset('/compTime', data=comp_time.reshape(1, -1))
        f.create_dataset('/decompTime', data=decomp_time.reshape(1, -1))
        f.create_dataset('/compRatio', data=comp_ratio.reshape(1, -1))

    # Optional: output file for performance plots
    col = lambda a: np.asarray(a).reshape(-1, 1)
    savemat(os.path.join(matdir, 'Challenge1_2_POD_performance.mat'), {
        'origField': orig_field, 'recField': rec_field, 'varName': var_name,
        'vN': col(vN), 'rmse': col(rmse), 'compTime': col(comp_time),
        'decompTime': col(decomp_time), 'compRatio': col(comp_ratio),
        'x': col(x), 'y': col(y), 'z': col(z),
    })


if __name__ == '__main__':
    main()
