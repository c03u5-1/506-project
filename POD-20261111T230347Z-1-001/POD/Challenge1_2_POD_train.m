%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Challenge 1.2: Compressionof 3-D turbulent boundarylayer velocity fields
%
% Given 50 volumetric snapshots of the streamwise velocity from a
% turbulent boundary layer, compress the data to maximize the
% compression ratio and minimize the total compression-reconstruction
% time for a target error level.
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Classical method: POD
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% This script performs three steps:
%
% (1) Reads the training dataset
% (2) Computes POD modes and coefficients using the snapshots method for
%     multiple truncation levels, enabling compression and reconstruction
%     of the flow fields
% (3) Writes an output file that is later used to evaluate
%     compression–reconstruction performance on the test dataset
%
% Datasets, challenge details and submission guidelines are
% maintained on the website:
% https://fluids-challenge.engin.umich.edu/
%
% 1/8/2026, initial version, AST <adrianld@caltech.edu>
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% -------------------------------------------------------------------------
% Computes and saves the first N POD modes of U (3-D field) for each N in v_modes
% Input Uvol has dimensions [nx × ny × nz × ns]
% -------------------------------------------------------------------------
clear all

% 1) Load data
disp('loading data...')
datafile = '../data/Challenge1.2_train.h5';
disp(datafile)
Uvol = double(h5read(datafile,'/U'));   % [nx × ny × nz × ns]
x    = double(h5read(datafile,'/x'));      % [nx×1]
y    = double(h5read(datafile,'/y'));      % [ny×1]
z    = double(h5read(datafile,'/z'));      % [nz×1]

% 2) Snapshot sizes and user settings
[nx, ny, nz, ns] = size(Uvol);
v_modes          = [50 100 200 400];
output_dir       = 'output';
if ~exist(output_dir,'dir')
    mkdir(output_dir);
end

% 3) Build data matrix X: each column is a snapshot [nx*ny*nz × 1]
X = reshape(Uvol, nx*ny*nz, ns);

% 4) Subtract mean
Xmean = mean(X, 2);
Xc    = X - Xmean;

% 5) Method‐of‐snapshots: small correlation matrix
C = (Xc' * Xc) / (ns - 1);

% 6) Loop over each desired N
for ii = 1:numel(v_modes)
    N = v_modes(ii);
    if N >= ns
        warning('Requested N = %d ≥ ns = %d; skipping.', N, ns);
        continue
    end

    % 6a) Eigen‐decomposition of C for leading N modes
    [Vsnap, D] = eigs(C, N, 'LM');
    lambda = diag(D);        % eigenvalues (mode energies)

    % 6b) Spatial modes: un‐normalized
    Phi = Xc * Vsnap;        % size [nx*ny*nz × N]
    % normalize each mode
    for j = 1:N
        Phi(:,j) = Phi(:,j) / norm(Phi(:,j));
    end

    % 6c) Temporal coefficients: a_j(t) = Xc' * Φ_j
    TemporalCoeffs = Xc' * Phi;   % [ns × N]

    % 6d) Reshape spatial modes back to [nx × ny × nz × N]
    PODmodes = reshape(Phi, nx, ny, nz, N);

    % 6e) Save results
    fname = fullfile(output_dir, sprintf('Challenge1_2_POD_N%d.mat', N));
    save(fname, 'PODmodes', 'TemporalCoeffs', 'lambda', ...
                 'Xmean', 'x', 'y', 'z', '-v7.3');
    fprintf('Saved POD modes for N = %3d to %s\n', N, fname);
end
