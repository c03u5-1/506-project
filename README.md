# 506-project
Fluids challenge 1.2: compressing 3-D turbulent boundary layer velocity fields (`U`, 500 snapshots on a 256×64×256 grid), comparing a classical method (POD) against a 3-D CNN autoencoder (CNN-AE).

## Scripts (run in this order)

| Script | Purpose |
|---|---|
| `make_split.py` | Splits `Challenge1.2_train-001.h5` into a train file and a 50-snapshot held-out test file (`Challenge1.2_test.h5`). |
| `visualize_data.py` | Optional. Plots 3-D isosurfaces of the streamwise fluctuation u′ (red = high-speed, blue = low-speed streaks). |
| POD | See [POD workflow](#pod-workflow) for training and evaluation. |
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

POD scripts generate models, coefficients, and reports in `output_pod_*/`. Selected results are available in [results/pod](results/pod).

## Notes
- Data files (`*.h5`) are gitignored. File paths at the top of each script are hard-coded to a local Windows path and need editing on another machine.

## POD workflow

Run from the repository root with Python, NumPy, h5py, and Matplotlib.
The inputs and generated model files are large, so allow sufficient disk space.

1. Place the original 500-snapshot `Challenge1.2_train-001.h5` in the repository
   root. Run `make_split.py`, `data_diagnostics.py`, and `make_split_blocked.py`
   in that order. Check the paths at the top of the shared preprocessing
   scripts. For the same original dataset, you can copy the tracked
   `output/data_diagnostics_1.npz` to `output/data_diagnostics.npz` in place of
   regenerating the diagnostics. The blocked split has 385 training, 45
   validation, and 50 internal test snapshots, with two 10-snapshot gaps.
2. Run `POD_baseline.py`, `POD_train.py`, and `POD_evaluate.py` for the global
   POD workflow. Run `POD_official_baseline.py` for the weighted and unweighted
   global benchmarks. Both workflows use the internal blocked test split.
3. Run `POD_local_baseline.py --standard`, then `POD_local_baseline.py` for
   the extended square-block sweep. Run `POD_anisotropic_baseline.py` for the
   rectangular-block sweep and `POD_adaptive_baseline.py` for mode allocation.
4. Run `POD_local_train.py`, then `POD_local_evaluate.py` using the local models
   and the global benchmark outputs. Run `POD_physical_analysis.py` to examine
   wall-normal profiles, directional spectra, and block boundaries.
5. Run `POD_interface_optimization.py` on validation data, then
   `POD_interface_evaluate.py` on the internal test data. The evaluation
   consumes `output_pod_interface_optimization/selected_correction.h5`.
6. Run `POD_final_train.py` on all 500 snapshots to generate
   `output_pod_final/POD_final_IR_ALPOD.h5`. Inspect it with
   `POD_inspect_final.py` and run `python POD_codec.py --help` for encoding
   and decoding commands.

The final figure script plots embedded benchmarks from the development
experiments. Its test results refer to the internal blocked test set. The final
model trained on all 500 snapshots has no reported official withheld-test score.

`POD_CNN_comparison.py` reads the published CNN-AE scores from
`output_bzfc120/Challenge1_2_AE_performance.h5`. The tracked draft evaluator
specifies the blocked test input and wall-normal weighting, but points at a
different checkpoint directory. Confirm the test data and evaluator used for
the published CNN-AE scores before reporting a like-for-like comparison.
