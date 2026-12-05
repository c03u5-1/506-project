#!/usr/bin/env python3
"""
Challenge 1.2: Compression of 3-D turbulent boundary layer velocity fields

Given 50 volumetric snapshots of the streamwise velocity from a
turbulent boundary layer, compress the data to maximize the
compression ratio and minimize the total compression-reconstruction
time for a target error level.

Classical method: CNN-AE

This script performs two steps:

(1) Reads the CNN-AE models trained with Challenge1_2_AE_train.py
(2) Evaluates the compression-reconstruction performance metrics on
    the test dataset, serving as an example of the expected output
    format and coding structure for submissions to the challenge POC

Datasets, challenge details and submission guidelines are
maintained on the website:
https://fluids-challenge.engin.umich.edu/

1/8/2026, initial version, AST <adrianld@caltech.edu>
(Python/PyTorch port of Challenge1_2_AE_evaluate.m)
"""
import os
import time

import h5py
import numpy as np
import torch
import torch.nn as nn
from scipy.io import savemat


# -------------------------------------------------------------------------
# 3D autoencoder architecture (must match Challenge1_2_AE_train.py)
# -------------------------------------------------------------------------
class CNNAE3D(nn.Module):
    def __init__(self, n_latent, enc_filters=(16, 32, 64, 128, 256)):
        super().__init__()
        dec_filters = enc_filters[::-1]

        enc = []
        c_in = 1
        for i, f in enumerate(enc_filters):
            s = (2, 1, 2) if i == len(enc_filters) - 1 else 2
            enc += [
                nn.Conv3d(c_in, f, kernel_size=3, stride=s, padding=1),
                nn.GroupNorm(8, f),
                nn.ReLU(inplace=True),
            ]
            c_in = f
        self.encoder = nn.Sequential(*enc)

        self.latent_conv = nn.Conv3d(c_in, n_latent, kernel_size=3, padding=1)

        dec = []
        c_in = n_latent
        for i, f in enumerate(dec_filters):
            dec += [
                nn.ConvTranspose3d(c_in, f, kernel_size=(4, 3, 4) if i == 0 else 4,
                                   stride=(2, 1, 2) if i == 0 else 2, padding=1),
                nn.GroupNorm(8, f),
                nn.ReLU(inplace=True),
                nn.Conv3d(f, f, kernel_size=3, padding=1),
                nn.GroupNorm(8, f),
                nn.ReLU(inplace=True),
            ]
            c_in = f
        self.decoder = nn.Sequential(*dec)

        self.conv_out = nn.Conv3d(c_in, 1, kernel_size=3, padding=1)

    def encode(self, x):
        """Compression: output of 'latent_conv'"""
        return self.latent_conv(self.encoder(x))

    def decode(self, z):
        return self.conv_out(self.decoder(z))

    def forward(self, x):
        return self.decode(self.encode(x))


def main():
    # --- User Inputs -------------------------------------------------------
    # This script expects U of size [nx, ny, nz, ns] and vector y
    fname = 'Challenge1.2_blk_test.h5'
    if not os.path.isfile(fname):
        raise FileNotFoundError(f'File not found: {fname}\nStopping script.')
    print(fname)
    with h5py.File(fname, 'r') as f:
        # .T reverses the axes so that U has MATLAB's [nx, ny, nz, ns] layout
        U = f['/U'].astype(np.float32)[()].T
        x = f['/x'][()].ravel()
        y = f['/y'][()].ravel()
        z = f['/z'][()].ravel()

    latent_dims = [5]  # these are not actual latent dim, just a label
    autoenc_dir = 'output_blocked_zflip_crop60/'

    sample_idx = 20 - 1  # just select one snapshot to plot later (MATLAB: 20)

    # --- GPU Option --------------------------------------------------------
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    mini_batch_size = 4

    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize()

    # --- Data Dimensions ---------------------------------------------------
    nx, ny, nz, ns = U.shape

    # --- Prepare Input -----------------------------------------------------
    # Single-channel 3D field: X is [ns 1 nx ny nz]
    Xo = torch.from_numpy(
        np.ascontiguousarray(np.moveaxis(U, 3, 0), dtype=np.float32)
    ).unsqueeze(1)  # for computing actual RMSE
    del U

    print('Standarize U...')
    net_file = os.path.join(autoenc_dir, f'Challenge1_2_AE_latent{latent_dims[0]}.pt')
    print(f'Loading prof, scale: {net_file}')
    ckpt = torch.load(net_file, map_location='cpu')
    prof, scale = ckpt['prof'], ckpt['scale']
    X = (Xo - prof.view(1, 1, 1, ny, 1)) / scale

    # --- Initialize Metrics ------------------------------------------------
    num_lat = len(latent_dims)
    rmse = np.zeros(num_lat)
    comp_time = np.zeros(num_lat)
    decomp_time = np.zeros(num_lat)
    comp_ratio = np.zeros(num_lat)

    # Spatial weighting along the y-dimension
    dy = np.diff(y)
    dy = np.append(dy, dy[-1])
    w = torch.from_numpy(dy.astype(np.float32)).reshape(1, 1, 1, ny, 1)

    batches = [slice(i, min(i + mini_batch_size, ns)) for i in range(0, ns, mini_batch_size)]

    # --- Compute Metrics for Each Latent Dimension -------------------------
    for k, d in enumerate(latent_dims):
        net_file = os.path.join(autoenc_dir, f'Challenge1_2_AE_latent{d}.pt')
        print(f'Loading network: {net_file}')
        ckpt = torch.load(net_file, map_location='cpu')
        net = CNNAE3D(ckpt['n_latent'])
        net.load_state_dict(ckpt['state_dict'])
        net = net.to(device).eval()

        Xpred = torch.empty_like(X)     # filled batch by batch (normalized units)

        with torch.inference_mode():
            # Compression (encoding) time
            sync()
            t0 = time.perf_counter()
            Zall = [net.encode(X[b].to(device)).cpu() for b in batches]
            sync()
            comp_time[k] = time.perf_counter() - t0

            # Compression+Reconstruction (encoding+decoding) time
            sync()
            t0 = time.perf_counter()
            for b in batches:
                Xpred[b] = net(X[b].to(device)).cpu()
            sync()
            total_time = time.perf_counter() - t0
            decomp_time[k] = total_time - comp_time[k]

        # RMSE (weighted along y), one batch at a time to avoid big temporaries
        numer, denom = 0.0, 0.0
        for b in batches:
            xp = Xpred[b] * scale + prof.view(1, 1, 1, ny, 1)
            xo = Xo[b]
            numer += ((xp - xo) ** 2 * w).sum(dtype=torch.float64).item()
            denom += (xo ** 2 * w).sum(dtype=torch.float64).item()
        rmse[k] = (numer / denom) ** 0.5
        print(f'RMSE: {rmse[k]}')

        # Compression ratio: original vs latent elements per sample
        orig_elems = X[0].numel()          # = nx*ny*nz
        latent_elems = Zall[0][0].numel()  # latent elements per sample
        comp_ratio[k] = orig_elems / latent_elems

        del net
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    # --- Example Reconstruction Visualization ------------------------------
    orig_field = Xo[sample_idx, 0].numpy()
    rec_field = (Xpred[sample_idx, 0] * scale + prof.view(1, ny, 1)).numpy()

    # --- Save Results ------------------------------------------------------
    os.makedirs('autoenc_dir', exist_ok=True)

    # Mandatory format: Write variables to an HDF5 (.h5) file
    # (stored as [n, 1] to match the layout MATLAB's h5create produces for a 1 x n array)
    h5file = os.path.join(autoenc_dir, 'Challenge1_2_AE_performance.h5')
    if os.path.isfile(h5file):
        os.remove(h5file)
    with h5py.File(h5file, 'w') as f:
        f.create_dataset('/rmse', data=rmse.reshape(-1, 1))
        f.create_dataset('/compTime', data=comp_time.reshape(-1, 1))
        f.create_dataset('/decompTime', data=decomp_time.reshape(-1, 1))
        f.create_dataset('/compRatio', data=comp_ratio.reshape(-1, 1))

    # Optional: output file in .mat format for performance plots
    savemat(os.path.join(autoenc_dir, 'Challenge1_2_AE_performance.mat'), {
        'rmse': rmse, 'compTime': comp_time, 'decompTime': decomp_time,
        'compRatio': comp_ratio, 'recField': rec_field, 'origField': orig_field,
        'x': x, 'y': y, 'z': z, 'latentDims': np.array(latent_dims),
    })


if __name__ == '__main__':
    main()
