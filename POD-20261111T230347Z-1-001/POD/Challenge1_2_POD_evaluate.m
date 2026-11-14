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
% This script performs two steps:
%
% (1) Reads the POD modes and coefficients computed with
%     Challenge1_2_POD_train.m
% (2) Evaluates the compression–reconstruction performance metrics on
%     the test dataset, serving as an example of the expected output
%     format and coding structure for submissions to the challenge POC
%
% Datasets, challenge details and submission guidelines are
% maintained on the website:
% https://fluids-challenge.engin.umich.edu/
%
% 1/8/2026, initial version, AST <adrianld@caltech.edu>
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% -------------------------------------------------------------------------
% Computes RRMSE, compression/decompression times, and compression ratios
% for POD truncation levels N on a single 3D variable U [nx×ny×nz×ns],
% then saves one example reconstruction.
% -------------------------------------------------------------------------
clear all
sampleIdx = 20;  % pick any sample
    
%% 1) Load original data and grids
datafile = '../data/Challenge1.2_test.h5';
if ~isfile(datafile)
    error('File not found: %s\nStopping script.', datafile);
end
disp(['Loading data from ', datafile])
U = h5read(datafile, '/U');    % [nx × ny × nz × ns]
x = h5read(datafile, '/x');    % [nx × 1]
y = h5read(datafile, '/y');    % [ny × 1]
z = h5read(datafile, '/z');    % [nz × 1] 
vN = [50 100 200 400]';

[nx, ny, nz, ns] = size(U);
NXNYNZ = nx * ny * nz;

% build wall-normal weights
dy = diff(y);
dy = [dy; dy(end)];
w  = reshape(dy, [1, ny, 1, 1]);

% flatten snapshots
X  = reshape(U, NXNYNZ, ns);         % [nx*ny*nz × ns]
Xo = reshape(X, [nx, ny, nz, ns]);   % original 4-D field

%% 2) Setup output arrays
matdir     = 'output';
nCases     = numel(vN);
rmse       = zeros(nCases,1);
compTime   = zeros(nCases,1);
decompTime = zeros(nCases,1);
compRatio  = zeros(nCases,1);

%% 3) Loop over each POD truncation level
for ii = 1:nCases
    N     = vN(ii);
    fname = fullfile(matdir, sprintf('Challenge1_2_POD_N%d.mat', N));
    disp(['Loading POD modes: ', fname])
    S         = load(fname, 'PODmodes', 'Xmean');
    PODmodes  = S.PODmodes;    % [nx × ny × nz × N]
    Xmean     = S.Xmean;       % [nx*ny*nz × 1]

    % compute compression ratio
    compRatio(ii) = (NXNYNZ * ns) / (N * ns);

    % center data
    Xc = X - Xmean;

    % reshape modes to 2-D
    Phi = reshape(PODmodes, [NXNYNZ, N]);  % [nx*ny*nz × N]

    % compression
    tic;
    Coefs       = Phi' * Xc;      % [N × ns]
    compTime(ii) = toc;

    % decompression
    tic;
    Xrec_flat   = Phi * Coefs + Xmean;  % [nx*ny*nz × ns]
    decompTime(ii) = toc;

    % reshape back to 4-D
    Xrec = reshape(Xrec_flat, [nx, ny, nz, ns]);

    % weighted RRMSE
    E2  = (Xrec - Xo).^2;
    S2  = Xo.^2;
    num = sum(E2 .* w, 'all');
    den = sum(S2 .* w, 'all');
    rmse(ii) = sqrt(num / den);

    fprintf('N=%4d : RMSE=%.3e, t_c=%.3fs, t_d=%.3fs, CR=%.1f\n', ...
            N, rmse(ii), compTime(ii), decompTime(ii), compRatio(ii));
end

%% 4) Save one example reconstruction
origField = squeeze(U(:,:,:,sampleIdx));
recField  = squeeze(Xrec(:,:,:,sampleIdx));
varName   = 'U';

% Mandatory format: Write variables to an HDF5 (.h5) file 
h5file = fullfile(matdir,'Challenge1_2_POD_performance.h5');
if exist(h5file,'file') == 2
    delete(h5file);
end
h5create(h5file,'/rmse',       size(rmse),       'Datatype', class(rmse));
h5write (h5file,'/rmse',       rmse);
h5create(h5file,'/compTime',   size(compTime),   'Datatype', class(compTime));
h5write (h5file,'/compTime',   compTime);
h5create(h5file,'/decompTime', size(decompTime), 'Datatype', class(decompTime));
h5write (h5file,'/decompTime', decompTime);
h5create(h5file,'/compRatio',  size(compRatio),  'Datatype', class(compRatio));
h5write (h5file,'/compRatio',  compRatio);

% Optional: output file for performance plots
save(fullfile(matdir,'Challenge1_2_POD_performance.mat'), ...
     'origField','recField','varName','vN','rmse', ...
     'compTime','decompTime','compRatio','x','y','z');

