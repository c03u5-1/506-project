%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Challenge 1.2: Compressionof 3-D turbulent boundarylayer velocity fields
%
% Given 50 volumetric snapshots of the streamwise velocity from a
% turbulent boundary layer, compress the data to maximize the
% compression ratio and minimize the total compression-reconstruction
% time for a target error level.
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Classical method: CNN-AE
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% This script performs two steps:
%
% (1) Reads the CNN-AE models trained with Challenge1_1_AE_train.m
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
clear all

%--- User Inputs --------------------------------------------------------
% This script expects U of size [nx, ny, nz, ns] and vector y
fname       = '../data/Challenge1.2_test.h5'; 
if ~isfile(fname)
    error('File not found: %s\nStopping script.', fname);
end
disp(fname)
U = h5read(fname,'/U');
x = h5read(fname,'/x');
y = h5read(fname,'/y');
z = h5read(fname,'/z');

latentDims  = [1 10 100]; % these are not actual latent dim, just a label
autoencDir  = 'output/';

sampleIdx = 20; % just select one snapshot to plot later 

%--- GPU Option ---------------------------------------------------------
opts = {'ExecutionEnvironment','gpu',...
        'MiniBatchSize', 4};     

%--- Data Dimensions ----------------------------------------------------
[nx, ny, nz, ns] = size(U);

%--- Prepare Input ------------------------------------------------------
% Single-channel 3D field: X is [nx × ny × nz × 1 × ns]
X = single(U);
X = reshape(X, [nx, ny, nz, 1, ns]);

disp('Standarize U...')
netFile  = fullfile(autoencDir, sprintf('Challenge1_2_AE_latent%d.mat', latentDims(1)));
disp(['Loading Xmin, Xmax: ' netFile]);
load(netFile,'Xmin','Xmax');
Xo = X; % for computing actual RMSE
X  = (X - Xmin) / (Xmax - Xmin); % for AE input

%--- Initialize Metrics -------------------------------------------------
numLat     = numel(latentDims);
rmse       = zeros(1, numLat);
compTime   = zeros(1, numLat);
decompTime = zeros(1, numLat);
compRatio  = zeros(1, numLat);

% Spatial weighting along the y-dimension 
dy = diff(y);
dy = [dy; dy(end)];                     
w  = reshape(dy, [1, numel(dy), 1, 1, 1]);  

%--- Compute Metrics for Each Latent Dimension --------------------------
for k = 1:numLat
    d        = latentDims(k);
    netFile  = fullfile(autoencDir, sprintf('Challenge1_2_AE_latent%d.mat', d));
    disp(['Loading network: ' netFile]);
    tmp      = load(netFile, 'autoencNet');
    net      = tmp.autoencNet;

    % Compression (encoding) time
    tic;
    Zall         = activations(net, X, 'latent_conv', opts{:});   % [1 × 1 × 1 × d × ns]
    compTime(k)  = toc;

    % Compression+Reconstruction (enconding+decoding) time
    tic;
    Xpred        = predict(net, X, opts{:});                     % [nx × ny × nz × 1 × ns]
    totalTime    = toc;
    decompTime(k)= totalTime - compTime(k);

    % RMSE (weighted along y)
    Xpred = Xpred*(Xmax-Xmin) + Xmin;
    E2    = (Xpred - Xo).^2;
    S2    = Xo.^2;
    numer = sum(E2 .* w, 'all');
    denom = sum(S2 .* w, 'all');
    rmse(k) = sqrt(numer / denom);
    disp(['RMSE: ',num2str(rmse(k))])

    % Compression ratio: original vs latent elements per sample
    origElems   = numel(X(:,:,:,1));        % = nx*ny*nz
    latentElems = numel(Zall(:,:,:,:,1));   % = d
    compRatio(k)= origElems / latentElems;
end

%--- Example Reconstruction Visualization -------------------------------
origField = Xo(:,:,:,1,sampleIdx);
recField  = squeeze(Xpred(:,:,:,1,sampleIdx));

%--- Save Results --------------------------------------------------------

% Mandaroty format: Write variables to an HDF5 (.h5) file
h5file = 'output/Challenge1_2_AE_performance.h5';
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

% Optional: output file in .mat format for performance plots
clear U E2 S2 net tmp;
save('output/Challenge1_2_AE_performance.mat', ...
     'rmse', 'compTime', 'decompTime', 'compRatio', 'recField', 'origField','x','y','z','latentDims');
