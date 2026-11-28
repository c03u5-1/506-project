#!/usr/bin/env python3
"""
Time-blocked train / validation / test split for Challenge 1.2.

The 500 snapshots are frames of ONE time series stored in shuffled order.
Neighbouring frames correlate ~0.53, frames two apart ~0.34, and frames more
than ~10-20 apart are unrelated. The old split (last 50 of the file) scatters
the test frames through the series, so most test frames sit right between two
training frames, and a model gets partial credit for remembering those
neighbours. Snapshots from a truly new time (like the organizers' held-out set)
would not give that help.

This script
  1. recovers the true time order from the Gram matrix that data_diagnostics.py
     saved (each frame's two strongest partners are its time neighbours), and
  2. splits by contiguous blocks of time, with unused gaps between them:
        [ train 385 ][ gap 10 ][ val 45 ][ gap 10 ][ test 50 ]
     (the direction of time is unknown and does not matter)
  3. writes
        Challenge1.2_blk_train.h5 : 385 train + 45 val snapshots, plus /val_idx
                                    (which rows are validation) and /orig_idx
        Challenge1.2_blk_test.h5  : 50 test snapshots, plus /orig_idx
     Snapshots are stored in true time order within each block.

Run from the folder with the current split files and output/data_diagnostics.npz:
    python make_split_blocked.py
"""
import h5py
import numpy as np

train_file = 'Challenge1.2_train_split.h5'      # current files (old numbering 0-449)
test_file = 'Challenge1.2_test.h5'              # (old numbering 450-499)
diag_file = 'output/data_diagnostics.npz'       # from data_diagnostics.py run on those files
out_train = 'Challenge1.2_blk_train.h5'
out_test = 'Challenge1.2_blk_test.h5'
n_test, n_val, gap = 50, 45, 10                 # gap of 10 frames: correlation ~0.05


def recover_order(G, n_ref):
    """Chain the snapshots by their strongest partners, starting from an end of the series."""
    S = np.arange(n_ref)
    g = G[:, S].mean(axis=1)
    C = G - g[:, None] - g[None, :] + g[S].mean()          # fluctuations about the mean field
    d = np.sqrt(np.diag(C))
    R = C / d[:, None] / d[None, :]
    np.fill_diagonal(R, -np.inf)
    second = np.sort(R, axis=1)[:, -2]                     # an end frame has only one strong partner
    order = [int(np.argmin(second))]
    used = np.zeros(len(G), bool)
    used[order[0]] = True
    for _ in range(len(G) - 1):
        r = np.where(used, -np.inf, R[order[-1]])
        v = int(np.argmax(r))
        order.append(v)
        used[v] = True
    order = np.array(order)
    return order, R[order[:-1], order[1:]], R


def main():
    G = np.load(diag_file)['G']
    with h5py.File(train_file, 'r') as f:
        n_tr = f['/U'].shape[0]
    n = len(G)

    order, links, R = recover_order(G, n_tr)
    print(f'Recovered time order of {n} snapshots: neighbour correlation mean {links.mean():.3f}, '
          f'weakest {links.min():.3f}')
    for lag in (1, 2, 3, 5, 10, 20):
        print(f'  {lag:2d} frames apart: correlation {np.mean(R[order[:-lag], order[lag:]]):.3f}')
    if links.min() < 0.3:
        raise RuntimeError('Some neighbour links are weak; the series may have gaps. Stopping.')

    n_train = n - n_test - n_val - 2 * gap
    train = order[:n_train]
    val = order[n_train + gap:n_train + gap + n_val]
    test = order[n - n_test:]
    print(f'Blocks in time: train {len(train)}, gap {gap}, val {len(val)}, gap {gap}, test {len(test)}')
    near = lambda A, B: np.mean(np.max(R[np.ix_(A, B)], axis=1))
    print(f'Nearest-training-snapshot correlation: val {near(val, train):.3f}, test {near(test, train):.3f}'
          f'  (old split: ~0.53)')

    with h5py.File(train_file, 'r') as ftr, h5py.File(test_file, 'r') as fte:
        Utr, Ute = ftr['/U'], fte['/U']

        def write(path, idx, extra):
            with h5py.File(path, 'w') as fo:
                dU = fo.create_dataset('/U', shape=(len(idx),) + Utr.shape[1:], dtype=Utr.dtype)
                for j, i in enumerate(idx):
                    dU[j] = Utr[i] if i < n_tr else Ute[i - n_tr]
                for name in ('x', 'y', 'z'):
                    fo.create_dataset('/' + name, data=ftr['/' + name][()])
                fo.create_dataset('/orig_idx', data=np.asarray(idx))   # 0-449 old train file, 450-499 old test
                for k, v in extra.items():
                    fo.create_dataset(k, data=v)
            print(f'Wrote {path}: {len(idx)} snapshots')

        write(out_train, np.concatenate([train, val]),
              {'/val_idx': np.arange(len(train), len(train) + len(val))})
        write(out_test, test, {})


if __name__ == '__main__':
    main()
