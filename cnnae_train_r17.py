#!/usr/bin/env python3
"""
Challenge 1.2: Compression of 3-D turbulent boundary layer velocity fields

Given 50 volumetric snapshots of the streamwise velocity from a
turbulent boundary layer, compress the data to maximize the
compression ratio and minimize the total compression-reconstruction
time for a target error level.

Classical method: CNN-AE

Trains a 3D CNN autoencoder for a 3D dataset U of size [256 64 256 500]
and saves the trained network and normalization parameters.

Datasets, challenge details and submission guidelines are
maintained on the website:
https://fluids-challenge.engin.umich.edu/

1/8/2026, initial version, AST <adrianld@caltech.edu>
(Python/PyTorch port of Challenge1_2_AE_train.m)
"""
import os
import time
import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# Values considered n_latent = [1, 10, 100]
# This is a pseudo-latent dimension. Actual latent dimension is higher
n_latent = 5
run_name = 'blocked_zflip_crop60'
zflip = True
crop = 224

# -------------------------------------------------------------------------
# 3D autoencoder architecture without skip-connections
# -------------------------------------------------------------------------
class CNNAE3D(nn.Module):
    def __init__(self, n_latent, enc_filters=(16, 32, 64, 128, 256)):
        super().__init__()
        dec_filters = enc_filters[::-1]

        # Encoder: [Conv3d -> BN -> ReLU -> AvgPool3d] x nBlocks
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

        # Bottleneck
        self.latent_conv = nn.Conv3d(c_in, n_latent, kernel_size=3, padding=1)

        # Decoder: [ConvT3d -> BN -> ReLU -> Conv3d -> BN -> ReLU] x nBlocks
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

        # Final output layer
        self.conv_out = nn.Conv3d(c_in, 1, kernel_size=3, padding=1)

    def encode(self, x):
        """Compression: output of 'latent_conv'."""
        return self.latent_conv(self.encoder(x))

    def decode(self, z):
        return self.conv_out(self.decoder(z))

    def forward(self, x):
        return self.decode(self.encode(x))

def batched_loss(model, X, idx, device, bs, w):
    """Half-MSE (MATLAB regressionLayer) over X[idx], evaluated in eval mode."""

    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            xb = X[idx[i:i + bs]].to(device)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                out = model(xb)
            total += 0.5 * (((out.float() - xb) ** 2) * w).sum().item()
            n += xb.numel()
    return total / n

def main():
    # 0) Select GPU device (if available)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True
    print('Selecting GPU device...')
    if torch.cuda.is_available():
        try:
            torch.cuda.set_device(0)
            device = torch.device('cuda', 0)
        except Exception:
            print('Warning: Could not select GPU device 0. Using default device.')
            device = torch.device('cuda')
    else:
        print('No GPU found; using CPU.')
        device = torch.device('cpu')

    # 1) Load data
    fname = r'Challenge1.2_blk_train.h5'
    print('Loading data from:')
    print(fname)
    try:
        with h5py.File(fname, 'r') as f:
            # .T reverses the axes so that U has MATLAB's [nx, ny, nz, ns] layout
            U = f['/U'][()].T
            x = f['/x'][()].ravel()
            y = f['/y'][()].ravel()
            z = f['/z'][()].ravel()
            val_idx = torch.from_numpy(f['/val_idx'][()].astype(np.int64))
    except Exception as e:
        raise RuntimeError('Failed to load data.') from e

    # 2) Prepare data
    nx, ny, nz, ns = U.shape
    print('Data size: [' + ' '.join(str(s) for s in (nx, ny, nz, ns)) + ']')

    # Reshape into [N C D H W] = [ns 1 nx ny nz]
    X = torch.from_numpy(
        np.ascontiguousarray(np.moveaxis(U, 3, 0), dtype=np.float32)
    ).unsqueeze(1)
    del U

    # 3) Define 3D autoencoder architecture without skip-connections
    print('Building 3D autoencoder...')
    model = CNNAE3D(n_latent).to(device)
    print(f'Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M')

    # 4) Set training options
    print('Setting training options...')
    batch_size = 2
    max_epochs = 60
    val_freq = 100                       # iterations

    is_val = torch.zeros(ns, dtype=torch.bool)
    is_val[val_idx] = True
    train_idx = torch.nonzero(~is_val).squeeze(1)

    prof = torch.zeros(ny)
    for i in train_idx:
        prof += X[i, 0].mean(dim=(0, 2))
    prof /= len(train_idx)
    X.sub_(prof.view(1, 1, 1, ny, 1))

    # Scale fluctuations to unit RMS (training snapshots only)
    sq = 0.0
    for i in train_idx:
        sq += float((X[i] ** 2).mean())
    scale = (sq / len(train_idx)) ** 0.5
    X.div_(scale)
    print(f'Fluctuation scale: {scale:.4f}')

    dy = np.diff(y)
    dy = np.append(dy, dy[-1])
    w = torch.from_numpy((dy / dy.mean()).astype(np.float32)).reshape(1, 1, 1, ny, 1).to(device)

    # L2 regularization on weights (conv biases excluded), as in MATLAB
    decay, no_decay = [], []
    for m in model.modules():
        if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d)):
            decay.append(m.weight)
            no_decay.append(m.bias)
        elif isinstance(m, nn.GroupNorm):
            decay += [m.weight, m.bias]
    optimizer = torch.optim.Adam(
        [{'params': decay, 'weight_decay': 1e-4},
         {'params': no_decay, 'weight_decay': 0.0}],
        lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

    # 5) Train the autoencoder  (press Ctrl+C to stop early)
    print('Training autoencoder...')
    iters_per_epoch = len(train_idx) // batch_size
    iteration = 0
    run_loss, run_n = 0.0, 0
    hist_iter, hist_train, hist_val = [], [], []
    out_dir = f'output_{run_name}'
    outname = f'{out_dir}/Challenge1_2_AE_latent{n_latent}.pt'
    os.makedirs(out_dir, exist_ok=True)
    best_val = float('inf')

    try:
        for epoch in range(1, max_epochs + 1):
            t0 = time.time()
            torch.cuda.reset_peak_memory_stats()
            model.train()
            perm = train_idx[torch.randperm(len(train_idx))]
            for b in range(iters_per_epoch):
                xb = X[perm[b * batch_size:(b + 1) * batch_size]].to(device)
                if zflip and torch.rand(1).item() < 0.5:
                    xb = torch.flip(xb, dims=[4]) # mirror in z (spanwise)
                if crop:                                # random sub-volume (shift in x and z)
                    ox = torch.randint(0, nx - crop + 1, (1,)).item()
                    oz = torch.randint(0, nz - crop + 1, (1,)).item()
                    xb = xb[:, :, ox:ox + crop, :, oz:oz + crop].contiguous()
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    out = model(xb)
                loss = 0.5 * (((out.float() - xb) ** 2) * w).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                iteration += 1
                run_loss += loss.item()
                run_n += 1
                if iteration == 1 or iteration % val_freq == 0:
                    val_loss = batched_loss(model, X, val_idx, device, batch_size, w)
                    train_loss = run_loss / run_n
                    hist_iter.append(iteration)
                    hist_train.append(train_loss)
                    hist_val.append(val_loss)
                    if val_loss < best_val:
                        best_val = val_loss
                        torch.save({'state_dict': model.state_dict(), 'n_latent': n_latent, 'prof': prof, 'scale': scale}, outname)
                    print(f'Epoch {epoch:4d}/{max_epochs} | Iter {iteration:6d} | '
                          f'epoch time {time.time() - t0:.0f}s | peak GPU mem {torch.cuda.max_memory_allocated() / 1e9:.2f} GB | '
                          f'LR {optimizer.param_groups[0]["lr"]:.2e} | '
                          f'Train loss {train_loss:.6e} | Val loss {val_loss:.6e}')
                    run_loss, run_n = 0.0, 0
                    model.train()
            scheduler.step()
            print(f'epoch time {time.time() - t0:.0f}s')
    except KeyboardInterrupt:
        print('\nTraining stopped early - saving what we have...')

    # 6) Save the network, normalization parameters, and loss history
    torch.save({'state_dict': model.state_dict(),
                'n_latent': n_latent,
                'prof': prof,
                'scale': scale}, outname.replace('.pt', '_last.pt'))
    print(best_val)
    print(f'Model and normalization parameters saved to {outname}')

    np.savez(f'{out_dir}/loss_history_latent{n_latent}.npz',
             iteration=hist_iter, train=hist_train, val=hist_val)

    # Plot the loss curves
    import matplotlib.pyplot as plt
    plt.figure()
    plt.semilogy(hist_iter, hist_train, label='Train loss')
    plt.semilogy(hist_iter, hist_val, label='Validation loss')
    plt.xlabel('Iteration')
    plt.ylabel('Half-MSE loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'{out_dir}/loss_curve_latent{n_latent}.png', dpi=150)
    plt.show()

    print('Training complete!')    

if __name__ == '__main__':
    main()