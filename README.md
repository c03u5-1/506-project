# 506-project
Fluids challenge 1.2: compressing 3-D turbulent boundary layer velocity fields (`U`, 500 snapshots on a 256×64×256 grid), comparing a classical method (POD) against a 3-D CNN autoencoder (CNN-AE).

## Scripts (run in this order)

| Script | Purpose |
|---|---|
| `make_split.py` | Splits `Challenge1.2_train-001.h5` into a train file and a 50-snapshot held-out test file (`Challenge1.2_test.h5`). |
| `visualize_data.py` | Optional. Plots 3-D isosurfaces of the streamwise fluctuation u′ (red = high-speed, blue = low-speed streaks). |
| `POD_train_draft.py` | POD baseline, step 1: computes POD modes/coefficients for N = 50, 100, 200, 400. |
| `POD_evaluate_draft.py` | POD baseline, step 2: reconstructs the test set and scores it. |
| `cnnae_train_draft.py` | CNN-AE step 1: trains one autoencoder per run. Set `n_latent` (1, 10, 100) at the top and rerun for each. |
| `cnnae_evaluate_draft.py` | CNN-AE step 2: loads the three trained models, reconstructs the test set, and scores it. |

The `.m` files in `AE/`, `POD/` and `plots/` are the original MATLAB reference code the Python scripts were ported from. `plots/` has the reference plotting script.

## Outputs (`output/`)

**From training (`cnnae_train_draft.py`)**
- `Challenge1_2_AE_latent{1,10,100}.pt`: trained network weights plus the min/max used to normalize the data. The number is a label, not the true latent size.
- `loss_history_latent*.npz`: iteration, training loss and validation loss, logged every 50 iterations.
- `loss_curve_latent*.png`: plot of that loss history (half-MSE, log scale).

**From evaluation (`cnnae_evaluate_draft.py`, POD equivalents named `*_POD_*`)**
- `Challenge1_2_AE_performance.h5`: the metrics file in the required challenge format. One value per latent setting:
  - `rmse`: relative RMSE of the reconstruction, weighted along the wall-normal axis. Lower is better.
  - `compRatio`: original elements per snapshot divided by latent elements. Higher is more compression.
  - `compTime`: seconds to encode the test set.
  - `decompTime`: seconds to decode it.
- `Challenge1_2_AE_performance.mat`: the same metrics plus one original and one reconstructed snapshot (index 19) and the grid. Used by the plotting scripts and by `visualize_data.py`.

**From visualization (`visualize_data.py`)**
- `viz3d_snapshot.html`: interactive isosurface view of one snapshot.
- `viz3d_reconstruction.html`: original vs. reconstruction side by side (needs the `.mat` file above).

POD outputs (`Challenge1_2_POD_N*.npz`, `Challenge1_2_POD_performance.h5/.mat`) are written to `output/` when the POD scripts are run and are not committed.

## Notes
- Data files (`*.h5`) are gitignored. File paths at the top of each script are hard-coded to a local Windows path and need editing on another machine.