#!/usr/bin/env python3
"""
3-D visualization of the Challenge 1.2 turbulent boundary layer data.

Draws isosurfaces of the streamwise velocity fluctuation u' = u - <u>_xz
  red  surface: u' = +THRESH_STD * std(u')   (high-speed regions)
  blue surface: u' = -THRESH_STD * std(u')   (low-speed regions / streaks)
plus an optional wall-parallel slice colored by u'.

Output: interactive HTML files (rotate / zoom / hover) saved in OUT_DIR and
opened in your browser.
  viz3d_snapshot.html       one snapshot from FNAME
  viz3d_reconstruction.html original vs CNN-AE reconstruction side by side
                            (needs the .mat file written by the evaluate script)

Install once:  pip install plotly scikit-image
"""
import os
import webbrowser

import h5py
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.io import loadmat
from skimage.measure import marching_cubes

# --- Settings -------------------------------------------------------------
FNAME = r'C:\Users\gcoff\Documents\506-project\Challenge1.2_test.h5'
SNAPSHOT = 0              # which snapshot to plot (0-based)
STRIDE = (2, 1, 2)        # downsampling in (x, y, z); (1, 1, 1) = full resolution
THRESH_STD = 2.0          # isosurface level in units of std(u'); lower = more structure
WALL_SLICE_IY = 2         # y-index of the colored wall-parallel slice; None = no slice
Y_STRETCH = 3.0           # stretch the wall-normal axis so the thin layer is visible
SHOW_POSITIVE = True      # draw the u' > 0 surface
SHOW_NEGATIVE = True      # draw the u' < 0 surface
MAT_FILE = 'output/Challenge1_2_AE_performance.mat'   # None to skip the comparison
OUT_DIR = 'output'
OPEN_IN_BROWSER = True
# --------------------------------------------------------------------------


def downsample(F, x, y, z):
    sx, sy, sz = STRIDE
    return F[::sx, ::sy, ::sz], x[::sx], y[::sy], z[::sz]


def iso_trace(F, x, y, z, level, color, name, showlegend):
    """Isosurface of F [nx, ny, nz] at `level` as a Mesh3d on the physical grid."""
    try:
        verts, faces, _, _ = marching_cubes(F, level=level)
    except ValueError:
        print(f'  warning: no surface at level {level:.3g} ({name}); try a lower THRESH_STD')
        return None
    # marching_cubes works in index space; map each axis to physical coordinates
    # (np.interp handles the non-uniform wall-normal grid correctly).
    vx = np.interp(verts[:, 0], np.arange(len(x)), x)
    vy = np.interp(verts[:, 1], np.arange(len(y)), y)
    vz = np.interp(verts[:, 2], np.arange(len(z)), z)
    print(f'  {name}: {len(faces):,} triangles')
    # Plotly axes: X = streamwise x, Y = spanwise z, Z = wall-normal y (vertical)
    return go.Mesh3d(x=vx, y=vz, z=vy, i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                     color=color, opacity=0.9, name=name, legendgroup=name,
                     showlegend=showlegend, flatshading=False,
                     lighting=dict(ambient=0.55, diffuse=0.8, specular=0.15))


def build_traces(F, x, y, z, thr, cmax, first):
    """All traces for one field F [nx, ny, nz] (fluctuation)."""
    F, x, y, z = downsample(F, x, y, z)
    traces = []
    if SHOW_POSITIVE:
        traces.append(iso_trace(F, x, y, z, +thr, 'crimson', f"u' = +{THRESH_STD:g} std", first))
    if SHOW_NEGATIVE:
        traces.append(iso_trace(F, x, y, z, -thr, 'royalblue', f"u' = -{THRESH_STD:g} std", first))
    if WALL_SLICE_IY is not None:
        iy = min(WALL_SLICE_IY // STRIDE[1], len(y) - 1)
        traces.append(go.Surface(
            x=x, y=z, z=np.full((len(z), len(x)), y[iy]), surfacecolor=F[:, iy, :].T,
            colorscale='RdBu', reversescale=True, cmin=-cmax, cmax=cmax,
            showscale=first, colorbar=dict(title="u'", len=0.6),
            name=f'wall slice y={y[iy]:.3g}', showlegend=False, opacity=1.0))
    return [t for t in traces if t is not None]


def scene_layout(x, y, z):
    r = np.array([np.ptp(x), np.ptp(z), np.ptp(y) * Y_STRETCH])
    r = r / r.max()
    return dict(xaxis_title='x (streamwise)', yaxis_title='z (spanwise)',
                zaxis_title='y (wall-normal)', aspectmode='manual',
                aspectratio=dict(x=r[0], y=r[1], z=r[2]),
                camera=dict(eye=dict(x=1.4, y=-1.8, z=0.9)))


def save(fig, name):
    path = os.path.abspath(os.path.join(OUT_DIR, name))
    fig.write_html(path, include_plotlyjs=True)     # embedded -> works offline
    print(f'Saved {path}')
    if OPEN_IN_BROWSER:
        webbrowser.open('file://' + path)


os.makedirs(OUT_DIR, exist_ok=True)

# ------------------------------- Snapshot ---------------------------------
with h5py.File(FNAME, 'r') as f:
    x = f['/x'][()].ravel()
    y = f['/y'][()].ravel()
    z = f['/z'][()].ravel()
    U = f['/U'][SNAPSHOT].T.astype(np.float32)       # on disk [ns,nz,ny,nx] -> [nx,ny,nz]

F = U - U.mean(axis=(0, 2), keepdims=True)           # fluctuation u'
sigma = float(F.std())
thr = THRESH_STD * sigma
print(f'{FNAME}\n  snapshot {SNAPSHOT}, grid {U.shape}, std(u\') = {sigma:.4g}, level = ±{thr:.4g}')

fig1 = go.Figure(build_traces(F, x, y, z, thr, cmax=thr, first=True))
fig1.update_layout(scene=scene_layout(x, y, z), legend=dict(x=0.02, y=0.98),
                   title=f"Snapshot {SNAPSHOT}: isosurfaces of u' (±{THRESH_STD:g} std)",
                   margin=dict(l=0, r=0, t=50, b=0))
save(fig1, 'viz3d_snapshot.html')

# ------------------------- Original vs reconstruction ---------------------
if MAT_FILE and os.path.isfile(MAT_FILE):
    M = loadmat(MAT_FILE)
    orig, rec = M['origField'], M['recField']
    xm, ym, zm = M['x'].ravel(), M['y'].ravel(), M['z'].ravel()
    rmse = M['rmse'].ravel()
    dims = M['latentDims'].ravel()

    prof = orig.mean(axis=(0, 2), keepdims=True)     # original's y-profile for both
    Fo, Fr = orig - prof, rec - prof
    thr2 = THRESH_STD * float(Fo.std())
    print(f'Comparison: level = ±{thr2:.4g} (from the original field)')

    fig2 = make_subplots(rows=1, cols=2, specs=[[{'type': 'scene'}, {'type': 'scene'}]],
                         subplot_titles=('Original',
                                         f'Reconstruction (latent label {dims[-1]}, '
                                         f'RMSE = {rmse[-1]:.3g})'))
    for t in build_traces(Fo, xm, ym, zm, thr2, cmax=thr2, first=True):
        fig2.add_trace(t, row=1, col=1)
    for t in build_traces(Fr, xm, ym, zm, thr2, cmax=thr2, first=False):
        fig2.add_trace(t, row=1, col=2)
    lay = scene_layout(xm, ym, zm)
    fig2.update_layout(scene=lay, scene2=lay, margin=dict(l=0, r=0, t=60, b=0),
                       title=f"Original vs reconstruction: isosurfaces of u' (±{THRESH_STD:g} std)")
    save(fig2, 'viz3d_reconstruction.html')
elif MAT_FILE:
    print(f'Skipping comparison: {MAT_FILE} not found (run the evaluate script first).')