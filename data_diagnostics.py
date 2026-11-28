#!/usr/bin/env python3
"""
Challenge 1.2 data diagnostics (CPU only, no training, no GPU).

Answers four questions that decide where the CNN-AE work goes next:

  1. Are x and z periodic?          -> which augmentations are physically valid
  2. How much of U is a time-constant mean?
                                    -> whether to subtract a 3-D mean field
                                       instead of only the mean profile U(y)
  3. How similar is snapshot i to snapshot i+lag?
                                    -> how many *independent* training examples
                                       we really have (overfitting) and how
                                       attractive temporal compression is
  4. What error does POD reach on our exact split?
                                    -> the real yardstick for the CNN-AE

Everything comes from one pass over the data: the y-weighted inner product
between every pair of the 500 snapshots (a 500 x 500 "Gram matrix"). POD error
for every number of modes follows from that matrix, so the multi-GB POD basis is
never built. The POD is weighted by dy, i.e. it is the best possible linear
basis for the challenge's own error metric.

Run from the folder that holds the .h5 files and cnnae_train_draft.py:
    python data_diagnostics.py
Needs ~3 GB of RAM. Takes a few minutes, mostly reading the files.
"""
import os
import time

import h5py
import numpy as np

train_file = 'Challenge1.2_train_split.h5'   # 450 snapshots, in time order
test_file = 'Challenge1.2_test.h5'           # the 50 snapshots right after them
kz = 8                                       # z-planes read per chunk (memory vs speed)
out_file = 'output/data_diagnostics.npz'
cnn_ref = (0.2126, 1280)                     # Run 12: test error, latent numbers per snapshot


def run12_split(n):
    """Rebuild Run 12's 405/45 train/validation split.

    cnnae_train_draft.py calls torch.manual_seed(0), builds the model (which
    draws random initial weights), then calls torch.randperm. Repeating the same
    calls gives the same split. Only valid while the model class is unchanged.
    """
    try:
        import torch
        from cnnae_train_draft import CNNAE3D
    except Exception as e:                      # torch missing, script not found, ...
        print(f'  (could not rebuild the Run 12 split: {e})')
        return None, None
    torch.manual_seed(0)
    CNNAE3D(5)
    all_idx = torch.randperm(n).numpy()
    n_val = round(0.1 * n)
    return np.sort(all_idx[n_val:]), np.sort(all_idx[:n_val])


def centered(G, S):
    """Inner products <U_i - m, U_k - m> where m = time-mean field of snapshots S."""
    g = G[:, S].mean(axis=1)
    return G - g[:, None] - g[None, :] + g[S].mean()


def about_profile(G, py, S, dy, nx, nz):
    """Inner products after subtracting the mean profile r(y) of snapshots S."""
    r = py[S].mean(axis=0) / (nx * nz)
    a = py @ (dy * r)
    c = nx * nz * np.sum(dy * r * r)
    return G - a[:, None] - a[None, :] + c


def about_xy_mean(G, Pxy, S, dy, nz):
    """Inner products after subtracting the z- and time-averaged mean R(x, y) of snapshots S."""
    R = Pxy[S].mean(axis=0) / nz                        # [ny, nx]
    a = Pxy.reshape(len(G), -1) @ (dy[:, None] * R).ravel()
    c = nz * np.sum(dy[:, None] * R * R)
    return G - a[:, None] - a[None, :] + c


def corr_from(M):
    d = np.sqrt(np.clip(np.diag(M), 1e-300, None))
    return M / d[:, None] / d[None, :]


def pod_test_error(G, S, T, D):
    """Weighted POD built from snapshots S (3-D mean field removed), scored on snapshots T.

    Returns err[N] for N = 0 .. n_modes (N = 0 is the mean field alone).
    """
    C = centered(G, S)
    lam, V = np.linalg.eigh(C[np.ix_(S, S)])
    order = np.argsort(lam)[::-1]
    lam, V = lam[order], V[:, order]
    keep = lam > lam[0] * 1e-10                      # centering leaves one zero mode
    lam, V = lam[keep], V[:, keep]
    A = (V.T @ C[np.ix_(S, T)]) / np.sqrt(lam)[:, None]   # POD coefficients [mode, test snapshot]
    e_total = np.diag(C)[T].sum()                    # test energy about the mean field
    captured = np.concatenate([[0.0], np.cumsum((A ** 2).sum(axis=1))])
    return np.sqrt(np.clip(e_total - captured, 0, None) / D)


def verdict(wrap, adj, far):
    if wrap < 0.05 * adj:
        return 'periodic, and the last plane repeats the first (drop it before shifting)'
    if wrap < 3 * adj:
        return 'periodic -> random circular shifts along this axis are valid augmentation'
    if wrap > 0.5 * far:
        return 'NOT periodic (the two end planes are as different as unrelated planes)'
    return 'unclear'


def main():
    t_start = time.time()
    print('=== 0. Data ===')
    with h5py.File(train_file, 'r') as ftr, h5py.File(test_file, 'r') as fte:
        Utr, Ute = ftr['/U'], fte['/U']
        n_tr, nz, ny, nx = Utr.shape
        n_te = Ute.shape[0]
        x = ftr['/x'][()].ravel()
        y = ftr['/y'][()].ravel()
        z = ftr['/z'][()].ravel()
        layout = 'contiguous' if Utr.chunks is None else f'chunked {Utr.chunks}'
        print(f'train: {train_file}  U {list(Utr.shape)} (ns, nz, ny, nx), {Utr.dtype}, {layout}')
        print(f'test : {test_file}  U {list(Ute.shape)}')
        n = n_tr + n_te

        dy = np.diff(y)
        dy = np.append(dy, dy[-1])                   # same weights as the evaluate script
        sw = np.sqrt(dy)[None, None, :, None]

        G = np.zeros((n, n))                         # G[i, k] = sum over grid of dy * U_i * U_k
        Pxy = np.zeros((n, ny, nx))                  # sum over z of U_i
        x_adj = x_wrap = x_far = 0.0
        z_adj, z_adj_n = 0.0, 0
        plane0 = planeL = planeM = prev_last = None

        print(f'Reading in chunks of {kz} z-planes...')
        for k0 in range(0, nz, kz):
            k1 = min(k0 + kz, nz)
            A = np.concatenate([Utr[:, k0:k1], Ute[:, k0:k1]], axis=0).astype(np.float64)
            Pxy += A.sum(axis=1)
            nk = k1 - k0
            x_adj += np.mean((A[..., 1:] - A[..., :-1]) ** 2) * nk
            x_wrap += np.mean((A[..., 0] - A[..., -1]) ** 2) * nk
            x_far += np.mean((A[..., 0] - A[..., nx // 2]) ** 2) * nk
            if nk > 1:
                z_adj += np.mean((A[:, 1:] - A[:, :-1]) ** 2) * (nk - 1)
                z_adj_n += nk - 1
            if k0 > 0:                                   # pair straddling the chunk boundary
                z_adj += np.mean((A[:, 0] - prev_last) ** 2)
                z_adj_n += 1
            prev_last = A[:, -1].copy()
            if k0 == 0:
                plane0 = A[:, 0].copy()
            if k0 <= nz // 2 < k1:
                planeM = A[:, nz // 2 - k0].copy()
            if k1 == nz:
                planeL = A[:, -1].copy()
            B = (A * sw).reshape(n, -1)
            G += B @ B.T
            del A, B
            if (k0 // kz) % 8 == 7 or k1 == nz:
                print(f'  z-planes {k1:4d}/{nz}  ({time.time() - t_start:.0f} s)')

    x_adj, x_wrap, x_far = x_adj / nz, x_wrap / nz, x_far / nz
    z_adj /= z_adj_n
    z_wrap = np.mean((plane0 - planeL) ** 2)
    z_far = np.mean((plane0 - planeM) ** 2)

    S = np.arange(n_tr)                    # all train-file snapshots
    T = np.arange(n_tr, n)                 # test snapshots (they come right after S in time)
    D = np.diag(G)[T].sum()                # denominator of the challenge metric
    with h5py.File(train_file, 'r') as f:
        fixed_val = f['/val_idx'][()] if '/val_idx' in f else None
    if fixed_val is not None:              # blocked split: validation rows are stored in the file
        V12 = np.sort(fixed_val.astype(int))
        S12 = np.setdiff1d(S, V12)
        print(f'(train file has a fixed validation block: {len(S12)} train / {len(V12)} val)')
        split_name = 'blocked split'
    else:
        S12, V12 = run12_split(n_tr)       # Run 12's 405 training / 45 validation snapshots
        split_name = 'Run 12'
    py = Pxy.sum(axis=2)                   # [n, ny] sum over x and z

    # ---------------------------------------------------------------------
    print('\n=== 1. Periodicity ===')
    print('Mean squared difference between two planes, relative to neighbouring planes (= 1):')
    for name, wrap, adj, far, c in (('x', x_wrap, x_adj, x_far, x), ('z', z_wrap, z_adj, z_far, z)):
        dc = np.diff(c)
        uniform = 'uniform' if np.ptp(dc) <= 1e-3 * abs(dc.mean()) else 'NON-uniform'
        print(f'  {name}: end planes (wrap-around) {wrap / adj:7.2f}   half a box apart {far / adj:7.2f}'
              f'   grid {uniform}, d{name} = {dc.mean():.4g}')
        print(f'     -> {verdict(wrap, adj, far)}')

    # ---------------------------------------------------------------------
    print('\n=== 2. Error of predicting only a time-constant mean (test set) ===')
    base = {}
    for key, label, M in (
            ('profile', 'mean profile U(y)  (what training subtracts now)', about_profile(G, py, S, dy, nx, nz)),
            ('xy', 'mean U(x,y)        (averaged over z and time)', about_xy_mean(G, Pxy, S, dy, nz)),
            ('field', '3-D mean U(x,y,z)  (averaged over time only)', centered(G, S))):
        base[key] = np.sqrt(np.diag(M)[T].sum() / D)
        print(f'  {label}: {100 * base[key]:5.1f}%')
    print('  A large drop below the first line means the CNN currently spends latent numbers\n'
          '  describing something that never changes, which a fixed mean could do for free.')

    # ---------------------------------------------------------------------
    print('\n=== 3. Time correlation between snapshots ===')
    corr_p = corr_from(about_profile(G, py, S, dy, nx, nz))
    corr_m = corr_from(centered(G, S))
    lags = [l for l in (1, 2, 3, 5, 10, 20, 50, 100, 200, 400) if l < n]
    lag_p = [np.mean(np.diag(corr_p, l)) for l in lags]
    lag_m = [np.mean(np.diag(corr_m, l)) for l in lags]
    print('Correlation of the fluctuations, averaged over all snapshot pairs that far apart')
    print(f'(1 = identical, 0 = unrelated). Snapshots 0-{n - 1} in file order, test = last {n_te}.')
    print('    lag    about U(y)    about 3-D mean field')
    for l, a, b in zip(lags, lag_p, lag_m):
        print(f'  {l:5d}      {a:6.3f}         {b:6.3f}')

    def nearest(targets, pool):
        c = corr_m[np.ix_(targets, pool)]
        j = c.argmax(axis=1)
        return c.max(axis=1), np.abs(targets - pool[j])

    print('Nearest training snapshot (correlation about the 3-D mean field):')
    c_te, d_te = nearest(T, S)
    print(f'  test snapshots vs the {len(S)} train-file snapshots:  mean {c_te.mean():.3f}'
          f'  (range {c_te.min():.3f} - {c_te.max():.3f}), median {np.median(d_te):.0f} snapshots apart')
    if S12 is not None:
        c_va, d_va = nearest(V12, S12)
        c_t2, _ = nearest(T, S12)
        print(f'  {split_name} validation vs its {len(S12)} training snapshots:  mean {c_va.mean():.3f}'
              f'  (range {c_va.min():.3f} - {c_va.max():.3f}), median {np.median(d_va):.0f} snapshots apart')
        print(f'  test vs the same {len(S12)} training snapshots:        mean {c_t2.mean():.3f}')
    print('  A copy of a snapshot with correlation c captures c^2 of its fluctuation energy.')

    # ---------------------------------------------------------------------
    print('\n=== 4. POD on our split (weighted POD, 3-D mean field removed, exact metric) ===')
    npts = nx * ny * nz
    err_all = pod_test_error(G, S, T, D)
    err_12 = pod_test_error(G, S12, T, D) if S12 is not None else None
    Ns = [N for N in (1, 2, 5, 10, 20, 50, 100, 150, 200, 256, 300, 400) if N < len(err_all)]
    Ns.append(len(err_all) - 1)
    hdr = f'basis from all {len(S)}' + (f'   basis from {split_name} {len(S12)}' if S12 is not None else '')
    print(f'   modes N   compression ratio   {hdr}')
    for N in Ns:
        row = f'  {N:7d}   {npts / N:15,.0f}x        {100 * err_all[N]:6.2f}%'
        if err_12 is not None and N < len(err_12):
            row += f'                {100 * err_12[N]:6.2f}%'
        print(row)
    e_ref, n_ref = cnn_ref
    print(f'  CNN-AE Run 12: {100 * e_ref:.2f}% at {npts / n_ref:,.0f}x ({n_ref} numbers per snapshot)')
    hit = np.nonzero(err_all <= e_ref)[0]
    if len(hit) and hit[0] == 0:
        print('  the mean field alone already matches it')
    elif len(hit):
        print(f'  POD matches it with N = {hit[0]} modes ({npts / hit[0]:,.0f}x)')
    else:
        print(f'  POD never reaches {100 * e_ref:.2f}%; its best is {100 * err_all[-1]:.2f}%'
              f' with {len(err_all) - 1} modes ({npts / (len(err_all) - 1):,.0f}x)')

    steps = (1, 2, 3, 6)
    subsets = [S[::k] for k in steps]
    N_lc = min(50, min(len(s) for s in subsets) - 1)
    print(f'POD with fewer, evenly spaced training snapshots (N = {N_lc} modes, same time window):')
    lc = []
    for k, Sk in zip(steps, subsets):
        lc.append(pod_test_error(G, Sk, T, D)[N_lc])
        print(f'  every {k} ({len(Sk):3d} snapshots): {100 * lc[-1]:6.2f}%')
    print('  If these barely differ, neighbouring snapshots add little new information.')

    os.makedirs(os.path.dirname(out_file) or '.', exist_ok=True)
    np.savez(out_file, G=G, py=py, x=x, y=y, z=z, lags=lags, lag_corr_profile=lag_p, lag_corr_meanfield=lag_m,
             pod_err_all=err_all, pod_err_run12=err_12 if err_12 is not None else np.array([]),
             base_profile=base['profile'], base_xy=base['xy'], base_field=base['field'],
             periodic_x=[x_wrap / x_adj, x_far / x_adj], periodic_z=[z_wrap / z_adj, z_far / z_adj],
             nearest_test=c_te, lc_steps=steps, lc_err=lc, lc_N=N_lc)
    print(f'\nSaved {out_file}   (total {time.time() - t_start:.0f} s)')


if __name__ == '__main__':
    main()