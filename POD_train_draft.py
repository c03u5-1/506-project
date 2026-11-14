#!/usr/bin/env python3
"""
Challenge 1.2: Compression of 3-D turbulent boundary layer velocity fields

Given 50 volumetric snapshots of the streamwise velocity from a
turbulent boundary layer, compress the data to maximize the
compression ratio and minimize the total compression-reconstruction
time for a target error level.

Classical method: POD

This script performs three steps:

(1) Reads the training dataset
(2) Computes POD modes and coefficients using the snapshots method for
    multiple truncation levels, enabling compression and reconstruction
    of the flow fields
(3) Writes an output file that is later used to evaluate
    compression-reconstruction performance on the test dataset

Datasets, challenge details and submission guidelines are
maintained on the website:
https://fluids-challenge.engin.umich.edu/

1/8/2026, initial version, AST <adrianld@caltech.edu>
(Python port of Challenge1_2_POD_train.m)
"""
import os
import warnings

import h5py
import numpy as np

# MATLAB used double precision. Use np.float32 to halve memory/disk use.
dtype = np.float64


def main():
    # 1) Load data
    print('loading data...')
    datafile = r'C:\Users\gcoff\Documents\506-project\Challenge1.2_train_split.h5'
    print(datafile)
    with h5py.File(datafile, 'r') as f:
        # .T reverses the axes so that Uvol has MATLAB's [nx, ny, nz, ns] layout
        Uvol = f['/U'].astype(dtype)[()].T            # [nx x ny x nz x ns]
        x = f['/x'][()].astype(np.float64).ravel()    # [nx]
        y = f['/y'][()].astype(np.float64).ravel()    # [ny]
        z = f['/z'][()].astype(np.float64).ravel()    # [nz]

    # 2) Snapshot sizes and user settings
    nx, ny, nz, ns = Uvol.shape
    v_modes = [50, 100, 200, 400]
    output_dir = 'output'
    os.makedirs(output_dir, exist_ok=True)

    # 3) Build data matrix X: each column is a snapshot [nx*ny*nz x 1]
    #    (order='F' reproduces MATLAB's column-major flattening)
    X = Uvol.reshape(nx * ny * nz, ns, order='F')

    # 4) Subtract mean (done in place to avoid a second copy of the data)
    Xmean = X.mean(axis=1)
    Xc = X
    Xc -= Xmean[:, None]

    # 5) Method-of-snapshots: small correlation matrix
    C = (Xc.T @ Xc) / (ns - 1)

    # Eigen-decomposition of C (ns x ns, symmetric), sorted by descending energy
    evals, evecs = np.linalg.eigh(C.astype(np.float64))
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]

    # 6) Loop over each desired N
    for N in v_modes:
        if N >= ns:
            warnings.warn(f'Requested N = {N} >= ns = {ns}; skipping.')
            continue

        # 6a) Leading N modes
        lam = evals[:N]                          # eigenvalues (mode energies)
        Vsnap = evecs[:, :N].astype(dtype)

        # 6b) Spatial modes: un-normalized, then normalize each mode
        #     (computed as (V' Xc')' so Phi is column-major: no copy on reshape)
        Phi = (Vsnap.T @ Xc.T).T                 # [nx*ny*nz x N]
        Phi /= np.linalg.norm(Phi, axis=0)

        # 6c) Temporal coefficients: a_j(t) = Xc' * Phi_j
        TemporalCoeffs = Xc.T @ Phi              # [ns x N]

        # 6d) Reshape spatial modes back to [nx x ny x nz x N]
        PODmodes = Phi.reshape(nx, ny, nz, N, order='F')

        # 6e) Save results
        fname = os.path.join(output_dir, f'Challenge1_2_POD_N{N}.npz')
        np.savez(fname, PODmodes=PODmodes, TemporalCoeffs=TemporalCoeffs,
                 lambda_=lam, Xmean=Xmean, x=x, y=y, z=z)
        print(f'Saved POD modes for N = {N:3d} to {fname}')


if __name__ == '__main__':
    main()
