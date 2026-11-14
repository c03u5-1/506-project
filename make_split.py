import h5py

# --- Edit these paths ---------------------------------------------------
src       = r'C:\Users\gcoff\Documents\506-project\Challenge1.2_train-001.h5'
dst_train = r'C:\Users\gcoff\Documents\506-project\Challenge1.2_train_split.h5'
dst_test  = r'C:\Users\gcoff\Documents\506-project\Challenge1.2_test.h5'
n_test    = 50      # snapshots held out for testing (taken from the end)
chunk     = 10      # snapshots copied at a time (keeps RAM low)
# ------------------------------------------------------------------------

with h5py.File(src, 'r') as fin:
    U = fin['/U']
    ns = U.shape[0]          # snapshot axis is the first axis on disk
    print('U on-disk shape:', U.shape)
    if ns <= n_test:
        raise ValueError(f'Only {ns} snapshots; cannot hold out {n_test}.')
    n_train = ns - n_test

    def write(path, start, stop):
        with h5py.File(path, 'w') as fout:
            dU = fout.create_dataset('/U', shape=(stop - start,) + U.shape[1:], dtype=U.dtype)
            for i in range(start, stop, chunk):
                j = min(i + chunk, stop)
                dU[i - start:j - start] = U[i:j]
            for name in ('x', 'y', 'z'):
                fout.create_dataset('/' + name, data=fin['/' + name][()])
        print(f'Wrote {path}: snapshots {start}..{stop - 1} ({stop - start})')

    write(dst_train, 0, n_train)
    write(dst_test, n_train, ns)