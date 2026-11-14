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
% (1) Reads the CNN-AE models trained with Challenge1_2_AE_train.m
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

% Script to train a 3D CNN autoencoder for a 3D dataset U of size [256 64 256 500]
clear all

% Values considered n_latent = [1 10 100];
% This is a pseudo-latent dimension. Actual latent dimension is higher
n_latent = 1;

%% 0) Select GPU device (if available)
disp('Selecting GPU device...');
if gpuDeviceCount > 0
    try
        gpuDevice(1);
    catch
        warning('Could not select GPU device 1. Using default device.');
    end
else
    disp('No GPU found; using CPU.');
end

%% 1) Load & downsample your data
fname = '../data/Challenge1.2_train.h5';
disp('Loading data from:');
disp(fname);
try
    U = h5read(fname,'/U');
    x = h5read(fname,'/x');
    y = h5read(fname,'/y');
    z = h5read(fname,'/z');
    assert(exist('U', 'var') && exist('x', 'var') && exist('z', 'var'), ...
        'load data did not produce required variables.');
catch
    error('Failed to load data.');
end

%% 2) Prepare data
[nx, ny, nz, ns] = size(U);
disp(['Data size: [', num2str([nx,ny,nz,ns]), ']']);

% Compute min and max for normalization
Xmin = min(U(:));
Xmax = max(U(:));
if Xmax == Xmin
    error('Data is constant; cannot normalize.');
end

% Reshape into [H W D C N]
X = reshape(U, [nx, ny, nz, 1, ns]);

% Normalize input to [0,1]
disp('Normalizing data to [0,1]...');
X = (X - Xmin) / (Xmax - Xmin);

%% 3) Define 3D autoencoder architecture without skip-connections
disp('Building 3D autoencoder...');

encFilters = [16 32 64 128 256];
decFilters = fliplr(encFilters);
nBlocks = numel(encFilters);

lgraph = layerGraph();
lgraph = addLayers(lgraph, image3dInputLayer([nx ny nz 1], 'Name', 'input', 'Normalization', 'none'));

% Encoder
for i = 1:nBlocks
    f = encFilters(i);
    convName = sprintf('enc_conv%d', i);
    bnName   = sprintf('enc_bn%d', i);
    reluName = sprintf('enc_relu%d', i);
    poolName = sprintf('enc_pool%d', i);
    block = [
        convolution3dLayer(3, f, 'Padding', 'same', 'Name', convName)
        batchNormalizationLayer('Name', bnName)
        reluLayer('Name', reluName)
        averagePooling3dLayer(2, 'Stride', 2, 'Name', poolName)
    ];
    lgraph = addLayers(lgraph, block);
    if i == 1
        lgraph = connectLayers(lgraph, 'input', convName);
    else
        lgraph = connectLayers(lgraph, sprintf('enc_pool%d', i-1), convName);
    end
end

% Bottleneck
lgraph = addLayers(lgraph, [
    convolution3dLayer([3, 3, 3], n_latent, 'Padding', 'same', 'Name', 'latent_conv')
    reluLayer('Name', 'latent_relu')
]);
lgraph = connectLayers(lgraph, sprintf('enc_pool%d', nBlocks), 'latent_conv');

% Decoder (fixed connections)
for i = 1:nBlocks
    fUp     = decFilters(i);
    upName  = sprintf('dec_up%d', i);
    bnUp    = sprintf('dec_bn%d', i);
    reluUp  = sprintf('dec_relu%d', i);
    convName= sprintf('dec_conv%d', i);
    bnPost  = sprintf('dec_bn%d_post', i);
    reluPost= sprintf('dec_relu%d_post', i);
    upBlock = [
        transposedConv3dLayer(4, fUp, 'Stride', 2, 'Cropping', 'same', 'Name', upName)
        batchNormalizationLayer('Name', bnUp)
        reluLayer('Name', reluUp)
    ];
    lgraph = addLayers(lgraph, upBlock);
    if i == 1
        lgraph = connectLayers(lgraph, 'latent_relu', upName);
    else
        lgraph = connectLayers(lgraph, sprintf('dec_relu%d_post', i-1), upName);
    end
    postBlock = [
        convolution3dLayer(3, fUp, 'Padding', 'same', 'Name', convName)
        batchNormalizationLayer('Name', bnPost)
        reluLayer('Name', reluPost)
    ];
    lgraph = addLayers(lgraph, postBlock);
    % Connect the ReLU output into the next conv layer
    lgraph = connectLayers(lgraph, reluUp, convName);
end

% Final output layers
lgraph = addLayers(lgraph, [
    convolution3dLayer(3, 1, 'Padding', 'same', 'Name', 'conv_out')
    regressionLayer('Name', 'output')
]);
lgraph = connectLayers(lgraph, sprintf('dec_relu%d_post', nBlocks), 'conv_out');

%% 4) Set training options with improved learning rate scheduling
disp('Setting training options...');
valIdx = randperm(ns, round(0.1*ns));
valData = {X(:,:,:,:,valIdx), X(:,:,:,:,valIdx)};
options = trainingOptions('adam', ...
    'ExecutionEnvironment', 'auto', ...
    'MiniBatchSize', 12, ...
    'MaxEpochs', 650, ...
    'InitialLearnRate', 1e-3, ...
    'LearnRateSchedule', 'piecewise', ...
    'LearnRateDropFactor', 0.5, ...
    'LearnRateDropPeriod', 100, ...
    'L2Regularization', 1e-4, ...
    'Shuffle', 'every-epoch', ...
    'Verbose', 1, ...
    'Plots', 'training-progress', ...
    'ValidationData', valData, ...
    'ValidationFrequency', 50);

%% 5) Train the autoencoder
disp('Training autoencoder...');
autoencNet = trainNetwork(X, X, lgraph, options);

%% 6) Save the trained network and normalization parameters
outname = sprintf('output/Challenge1_2_AE_latent%d.mat', n_latent);
save(outname, 'autoencNet', 'Xmin', 'Xmax', '-v7.3');
fprintf('Model and normalization parameters saved to %s\n', outname);

disp('Training complete!');
