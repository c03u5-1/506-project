#!/usr/bin/env python3
"""
Experiment D1: optimize the latent at compression time (no retraining).

Normal compression:  z = encoder(x)
This experiment:     start from z = encoder(x), then run gradient descent on z
                     itself, with the decoder frozen, to lower THIS snapshot's
                     y-weighted reconstruction error.

The encoder is a one-shot guess of the best latent, learned on the training
snapshots. On a new snapshot that guess is usually not the best latent the
decoder could use; the difference is called the "amortization gap". Gradient
descent on z closes part of it.

The decoder, the latent size and the compression ratio are unchanged, so
decompression is identical. Only compression gets slower. Nothing is retrained.

Reports the test error after several step counts, with the same metric as
cnnae_evaluate_draft.py. Step 0 is the plain encoder and should reproduce the
evaluate script's number (21.26% for Run 12).

Run from the project folder:   python cnnae_latent_opt.py
"""
import os
import time

import h5py
import numpy as np
import torch

from cnnae_train_draft import CNNAE3D    # the same class the checkpoint was trained with

# --- Settings ----------------------------------------------------------------
ckpt_file = 'output_blocked_zflip60/Challenge1_2_AE_latent5.pt'    # Run 12 best checkpoint
test_file = 'Challenge1.2_blk_test.h5'
report_steps = [0, 10, 25, 50]          # error is reported after this many steps
lr_rel = 0.03       # Adam step size, as a fraction of the RMS of the starting latent
lr_trials = []   # if not empty: try each on the first batch, use the best
trial_steps = 30                     # steps per trial (set lr_trials = [] once you know the best)
batch_size = 2      # snapshots optimized together: 2 for an 8 GB card, ~8 for 24 GB
use_bf16 = True     # bf16 for the optimization passes (GPU only); reported error is always fp32
out_file = 'output/latent_opt_results.npz'
# -----------------------------------------------------------------------------


def main():
    torch.backends.cudnn.benchmark = True
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    bf16 = use_bf16 and device.type == 'cuda'

    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize()

    # Test data and normalization, exactly as in cnnae_evaluate_draft.py
    with h5py.File(test_file, 'r') as f:
        U = f['/U'].astype(np.float32)[()].T
        y = f['/y'][()].ravel()
    nx, ny, nz, ns = U.shape
    Xo = torch.from_numpy(np.ascontiguousarray(np.moveaxis(U, 3, 0), dtype=np.float32)).unsqueeze(1)
    del U
    ckpt = torch.load(ckpt_file, map_location='cpu')
    prof, scale = ckpt['prof'], ckpt['scale']
    P = prof.view(1, 1, 1, ny, 1)
    X = (Xo - P) / scale

    net = CNNAE3D(ckpt['n_latent'])
    net.load_state_dict(ckpt['state_dict'])
    net = net.to(device).eval()
    for p in net.parameters():
        p.requires_grad_(False)          # frozen network: gradients only flow back to z

    dy = np.diff(y)
    dy = np.append(dy, dy[-1])
    w_metric = torch.from_numpy(dy.astype(np.float32)).reshape(1, 1, 1, ny, 1)   # as in evaluate
    w_loss = (w_metric / w_metric.mean()).to(device)                               # as in training

    def per_snapshot_loss(z, xb):
        """Training loss, one value per snapshot (GroupNorm is per snapshot, so they don't interact)."""
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
            out = net.decode(z)
        return 0.5 * (((out.float() - xb) ** 2) * w_loss).mean(dim=(1, 2, 3, 4))

    # Step-size trial: a short run per candidate on the first batch, keep the best.
    # A compressor always has the snapshot it is compressing, so choosing the step
    # size from that data is legitimate; the trial time is reported separately.
    lr_use = lr_rel
    if lr_trials:
        t_trial = time.perf_counter()
        xb = X[:batch_size].to(device)
        trial_loss = []
        for lr_r in lr_trials:
            with torch.no_grad():
                z0 = net.encode(xb)
            z = z0.clone().requires_grad_(True)
            opt = torch.optim.Adam([z], lr=lr_r * z0.pow(2).mean().sqrt().item())
            best = None
            for step in range(trial_steps + 1):
                with torch.set_grad_enabled(step < trial_steps):
                    loss = per_snapshot_loss(z, xb)
                best = loss.detach() if best is None else torch.minimum(best, loss.detach())
                if step < trial_steps:
                    opt.zero_grad(set_to_none=True)
                    loss.sum().backward()
                    opt.step()
                del loss
            trial_loss.append(best.mean().item())
        del xb, z, z0, opt
        lr_use = lr_trials[int(np.argmin(trial_loss))]
        print(f'Step-size trial ({trial_steps} steps on the first batch, {time.perf_counter() - t_trial:.0f} s):')
        for lr_r, l in zip(lr_trials, trial_loss):
            print(f'  lr_rel {lr_r:<6} loss {l:.5f}{"   <- used" if lr_r == lr_use else ""}')
        if lr_use in (lr_trials[0], lr_trials[-1]):
            print('  (best is at the edge of the list; consider extending lr_trials)')

    n_rep, max_steps = len(report_steps), max(report_steps)
    numer = np.zeros((n_rep, ns))        # per-snapshot weighted squared error, for each step count
    denom = np.zeros(ns)
    comp_time = np.zeros(n_rep)          # total compression time (all snapshots) to reach each step count
    first_curve = []                     # loss of the first batch at every step, to judge convergence
    n_batches = -(-ns // batch_size)
    print(f'{ns} test snapshots, {n_batches} batches of {batch_size}, up to {max_steps} steps, '
          f'lr_rel {lr_use}, {"bf16" if bf16 else "fp32"} on {device}')
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    t_wall = time.perf_counter()

    for bi, b0 in enumerate(range(0, ns, batch_size)):
        b = slice(b0, min(b0 + batch_size, ns))
        xb, xo = X[b].to(device), Xo[b]
        denom[b] = (xo ** 2 * w_metric).sum(dim=(1, 2, 3, 4), dtype=torch.float64).numpy()

        sync()
        t_start, t_eval, k = time.perf_counter(), 0.0, 0     # t_eval: time spent on fp32 checks (not counted)
        with torch.no_grad():
            z0 = net.encode(xb)                          # plain compression, fp32
        z = z0.clone().requires_grad_(True)
        opt = torch.optim.Adam([z], lr=lr_use * z0.pow(2).mean().sqrt().item())
        best_z = z0.clone()
        best_loss = torch.full((xb.shape[0],), float('inf'), device=device)

        for step in range(max_steps + 1):
            with torch.set_grad_enabled(step < max_steps):    # last step only needs the loss value
                loss = per_snapshot_loss(z, xb)
            with torch.no_grad():                        # keep the best latent seen so far
                better = loss < best_loss
                best_loss = torch.where(better, loss, best_loss)
                best_z = torch.where(better.view(-1, 1, 1, 1, 1), z, best_z)
            if bi == 0:
                first_curve.append(loss.detach().mean())
            report = step == report_steps[k]
            if report:                                   # compression time to reach this many steps
                sync()
                comp_time[k] += time.perf_counter() - t_start - t_eval
            if step < max_steps:
                opt.zero_grad(set_to_none=True)
                loss.sum().backward()
                opt.step()
            del loss                                     # free the graph before the next pass
            if report:                                   # fp32 reconstruction, as in evaluate (not timed)
                sync()
                t1 = time.perf_counter()
                with torch.no_grad():
                    xp = net.decode(best_z).cpu() * scale + P
                numer[k, b] = ((xp - xo) ** 2 * w_metric).sum(dim=(1, 2, 3, 4), dtype=torch.float64).numpy()
                k += 1
                sync()
                t_eval += time.perf_counter() - t1

        if bi == 0:
            t1 = time.perf_counter() - t_wall
            print(f'first batch took {t1:.1f} s -> whole run about {t1 * n_batches / 60:.1f} min')
        elif (bi + 1) % 5 == 0 or bi + 1 == n_batches:
            print(f'  batch {bi + 1}/{n_batches} done ({time.perf_counter() - t_wall:.0f} s)')

    err = np.sqrt(numer.sum(axis=1) / denom.sum())
    err_snap = np.sqrt(numer / denom)
    curve = torch.stack(first_curve).cpu().numpy()

    print('\n  steps   test error   change vs encoder   compression time (all snapshots)')
    for k, s in enumerate(report_steps):
        print(f'  {s:5d}    {100 * err[k]:7.3f}%      {100 * (err[k] - err[0]):+7.3f} pts       {comp_time[k]:8.1f} s')
    gain = 100 * (err_snap[0] - err_snap[-1])
    print(f'\nPer snapshot after {max_steps} steps: improvement {gain.min():.2f} to {gain.max():.2f} points'
          f' (median {np.median(gain):.2f}); {(gain > 0).sum()}/{ns} improved')
    last10 = curve[int(0.9 * max_steps)] / curve[-1] - 1
    print(f'First batch training loss: {curve[0]:.4f} -> {curve[-1]:.4f}; '
          f'still falling {100 * last10:.2f}% over the last 10% of steps')
    if device.type == 'cuda':
        print(f'Peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB')

    os.makedirs(os.path.dirname(out_file) or '.', exist_ok=True)
    np.savez(out_file, report_steps=report_steps, err=err, err_snap=err_snap, comp_time=comp_time,
             first_curve=curve, lr_rel=lr_use, batch_size=batch_size)
    print(f'Saved {out_file}')


if __name__ == '__main__':
    main()
