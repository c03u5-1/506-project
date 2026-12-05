# 506-project

MMAE 506 final project: [Fluids Challenge 1.2](https://fluids-challenge.engin.umich.edu/). Compress 3-D turbulent boundary layer snapshots of streamwise velocity `U` (500 snapshots of 256×64×256) and compare POD against a 3-D CNN autoencoder (CNN-AE) on y-weighted relative RMSE, compression ratio and speed.

Requires Python with NumPy, h5py and Matplotlib; the CNN-AE scripts also need PyTorch and SciPy.

## Programs (run in this order)

**1. Data preparation**
- `make_split.py`: splits the 500 snapshots into 450 train / 50 test.
- `data_diagnostics.py`: snapshot Gram matrix plus diagnostics (periodicity, time correlation, POD error); saves `output/data_diagnostics.npz`.
- `make_split_blocked.py`: time-blocked split (385 train / 45 val / 50 test, with gaps); writes `Challenge1.2_blk_train.h5` and `Challenge1.2_blk_test.h5`, which everything below uses.

**2. CNN-AE**
- `cnnae_train_L1.py`, `cnnae_train_L5.py`, `cnnae_train_L50.py`: final training scripts for latent sizes 1, 5 and 50. They are identical except for `n_latent`. Each trains 120 epochs with z-flip and random-crop augmentation.
- `cnnae_train_draft.py`: earlier 60-epoch baseline. `cnnae_latent_opt.py` imports its model class.
- `cnnae_evaluate.py`: scores a trained model on the test set and writes the challenge metrics (`.h5`, `.mat`).
- `cnnae_latent_opt.py`: experiment that refines each snapshot's latent by gradient descent at compression time, with no retraining.

**3. POD**
- `POD_baseline.py` → `POD_train.py` → `POD_evaluate.py`: global POD. `POD_official_baseline.py` adds the official-style weighted and unweighted benchmarks.
- `POD_local_baseline.py`, `POD_anisotropic_baseline.py`, `POD_adaptive_baseline.py`: block-wise (local) POD sweeps over square blocks, rectangular blocks and mode allocation.
- `POD_local_train.py` → `POD_local_evaluate.py`: train and evaluate the chosen local models. `POD_physical_analysis.py` checks wall-normal profiles, spectra and block-boundary error.
- `POD_interface_optimization.py` → `POD_interface_evaluate.py`: block-interface correction, tuned on validation data and scored on the test set.
- `POD_final_train.py`: final IR-ALPOD model (64 blocks, 6 modes each, 384 coefficients, about 10,900× compression) trained on all 500 snapshots.
- `POD_codec.py`: standalone encoder/decoder for that model (`info`, `self-test`, `encode`, `decode`). `POD_inspect_final.py` inspects the saved model.
- `POD_final_figures.py`, `POD_CNN_comparison.py`: final figures and the matched-compression POD vs CNN-AE comparison.

## Folders
- `output/`: data diagnostics (Gram matrix) and a 3-D snapshot visualization. The tracked `data_diagnostics_1.npz` can be copied to `data_diagnostics.npz` to skip rerunning `data_diagnostics.py`.
- `output_bzfc120/`: final CNN-AE results: checkpoints for latent 1, 5 and 50, loss histories and curves, latent-optimization results, and the performance file.
- `results/pod/`: selected POD results (CSVs and figures), one subfolder per stage. `output_pod_final_figures/` holds the final PDF figures.
- `output_pod_*/` (not tracked): where the POD scripts write their models and reports.

## Notes
- Data (`*.h5`) is gitignored. Put `Challenge1.2_train-001.h5` in the repo root. File paths are set at the top of each script.
- `cnnae_evaluate.py` (`autoenc_dir`) and `cnnae_latent_opt.py` (`ckpt_file`) point at older checkpoint folders. Set them to `output_bzfc120/` to use the committed models.
- The final POD model has no official withheld-test score. Reported POD test results are on the internal blocked test split.