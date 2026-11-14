%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Challenge 1.2: Compressionof 3-D turbulent boundarylayer velocity fields
%
% Given 50 volumetric snapshots of the streamwise velocity from a
% turbulent boundary layer, compress the data to maximize the
% compression ratio and minimize the total compression-reconstruction
% time for a target error level.
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Classical methods: POD and CNN-AE
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% This script performs four steps:
%
% (1) Reads the performance file from Challenge1_2_POD_evaluate.m
% (2) Reads the performance file from Challenge1_2_AE_evaluate.m
% (3) Generates the performance plots
% (4) Generates sample plots for reconstructed fields
%
% Datasets, challenge details and submission guidelines are
% maintained on the website:
% https://fluids-challenge.engin.umich.edu/
%
% 1/8/2026, initial version, AST <adrianld@caltech.edu>
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
clear all
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% Check files exists
fname = '../POD/mat/Challenge1_2_POD_performance.mat';
if ~isfile(fname)
    error('File not found: %s\nStopping script.', fname);
end
fname = '../AE/mat/Challenge1_2_AE_performance.mat';
if ~isfile(fname)
    error('File not found: %s\nStopping script.', fname);
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Get reference time to compression and reconstruction from POD with 100 modes
fname = '../POD/mat/Challenge1_2_POD_performance.mat';
load(fname,'compTime','decompTime','vN')
iref           = find(vN==100,1,'first');
compTime_ref   = compTime(iref);
decompTime_ref = decompTime(iref);
clear compTime decompTime fname
set(groot, 'DefaultFigureWindowStyle', 'normal')

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Plots performance for AE
fname = '../AE/mat/Challenge1_2_AE_performance.mat';
load(fname)
latentDims = latentDims*8*2*8; % actual latent dimension
delta_i = h5read('../Data/BLdns2_parameters.h5','/delta99_inlet');
x = x/delta_i;
y = y/delta_i;
z = 2*z/delta_i; % 2x because database is coarsen x2 in z
nF = 6;
rmse = 100*rmse;

%——— Create a 2×2 tiled layout for performance metrics ———
figure(1);
t = tiledlayout(2,2, ...
    'Padding',     'compact', ...
    'TileSpacing', 'compact');

%--- 1) Number of Modes vs. RMSE ---
nexttile(1); hold on, box on
plot(rmse, latentDims, '-o', 'MarkerFaceColor','auto');
grid on;
%xlabel('$\% \ \mathrm{RMSE}$');
ylabel('$\mathrm{Latent \ Dimension}$');
set(gca,'ysca','lo')
ax = gca; op = ax.OuterPosition;
iw = 0.03; ih = 0.03; ix = max(0, min(1-iw, op(1)-0.006)); iy = max(0, min(1-ih, op(2)+op(4)+0.002)); 
annotation(gcf,'textbox',[ix iy iw ih],'String','\textbf{a)}','Interpreter','latex','EdgeColor','none', ...
    'HorizontalAlignment','left','VerticalAlignment','top');

%--- 2) Compression Ratio vs. RMSE ---
nexttile(2); hold on, box on
plot(rmse, compRatio, '-d', 'MarkerFaceColor','auto');
grid on;
%xlabel('$\% \ \mathrm{RMSE}$');
ylabel('$\mathrm{Compression\ Ratio}$');
set(gca,'ysca','lo')
ax = gca; op = ax.OuterPosition;
iw = 0.03; ih = 0.03; ix = max(0, min(1-iw, op(1)-0.006)); iy = max(0, min(1-ih, op(2)+op(4)+0.002)); 
annotation(gcf,'textbox',[ix iy iw ih],'String','\textbf{b)}','Interpreter','latex','EdgeColor','none', ...
    'HorizontalAlignment','left','VerticalAlignment','top');

%--- 3) Compression Time vs. RMSE ---
nexttile(3); hold on, box on
plot(rmse, compTime/compTime_ref, '-s', 'MarkerFaceColor','auto');
grid on;
%xlabel('$\% \ \mathrm{RMSE}$');
xlabel('$\% \ \sqrt{\mathrm{NMSE}}$');
ylabel('$\mathrm{Compression\ Time}$');
set(gca,'ysca','lo')
ax = gca; op = ax.OuterPosition;
iw = 0.03; ih = 0.03; ix = max(0, min(1-iw, op(1)-0.006)); iy = max(0, min(1-ih, op(2)+op(4)+0.002)); 
annotation(gcf,'textbox',[ix iy iw ih],'String','\textbf{c)}','Interpreter','latex','EdgeColor','none', ...
    'HorizontalAlignment','left','VerticalAlignment','top');

%--- 4) Decompression Time vs. RMSE ---
nexttile(4); hold on, box on
plot(rmse, decompTime/decompTime_ref, '-^', 'MarkerFaceColor','auto');
grid on;
%xlabel('$\% \ \mathrm{RMSE}$');
xlabel('$\% \ \sqrt{\mathrm{NMSE}}$');
ylabel('$\mathrm{Reconstruction\ Time}$');
set(gca,'ysca','lo')
ylim([0.2 10])
ax = gca; op = ax.OuterPosition;
iw = 0.03; ih = 0.03; ix = max(0, min(1-iw, op(1)-0.006)); iy = max(0, min(1-ih, op(2)+op(4)+0.002)); 
annotation(gcf,'textbox',[ix iy iw ih],'String','\textbf{d)}','Interpreter','latex','EdgeColor','none', ...
    'HorizontalAlignment','left','VerticalAlignment','top');
 
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Plot performance for POD
fname = '../POD/mat/Challenge1_2_POD_performance.mat';
load(fname)
delta_i = h5read('../Data/BLdns2_parameters.h5','/delta99_inlet');
x = x/delta_i;
y = y/delta_i;
z = 2*z/delta_i;
rmse = 100*rmse;

%——— Create a 2×2 tiled layout for performance metrics ———
figure(1);

%--- 1) Number of Modes vs. RMSE ---
nexttile(1); hold on, box on
plot(rmse, vN, '-o', 'MarkerFaceColor','auto');
grid on;

legend('AE','POD'); legend boxoff

%--- 2) Compression Ratio vs. RMSE ---
nexttile(2); hold on, box on
plot(rmse, compRatio, '-d', 'MarkerFaceColor','auto');
grid on;

%--- 3) Compression Time vs. RMSE ---
nexttile(3); hold on, box on
plot(rmse, compTime/compTime_ref, '-s', 'MarkerFaceColor','auto');
grid on;

%--- 4) Decompression Time vs. RMSE ---
nexttile(4); hold on, box on
plot(rmse, decompTime/decompTime_ref, '-^', 'MarkerFaceColor','auto');
grid on;
ylim([0.3 14])

%---------------------------------------------------------------------%
% Figure formatting
set(groot, 'defaultAxesTickLabelInterpreter','latex');
set(groot, 'defaultLegendInterpreter','latex');
set(groot, 'defaultTextInterpreter','latex');
scalingFactor       = 2;
journalUnits        = 'inches';
widthInUnits        = 7;
journalFontSize     = 9;

set(findall(gcf,'type','Axes','-property','LineWidth'),'LineWidth',0.5); %0.035cm=1pt
set(findall(gcf,'-property','Interpreter'),'Interpreter','latex')
set(findall(gcf,'-property','TickLabelInterpreter'),'TickLabelInterpreter','latex')
set(findall(gcf,'-property','FontName'),'FontName','CMU Serif')
set(findall(gcf,'-property','FontSize'),'FontSize',scalingFactor*journalFontSize)
set(findall(gcf,'type','Axes'),'layer','top');
set(gcf,'PaperPositionMode','auto');

all_obj = findall(gcf);
obj     = findobj(all_obj,'ZColor',[0.1500    0.1500    0.1500]); set(obj,'ZColor',[0 0 0])
obj     = findobj(all_obj,'YColor',[0.1500    0.1500    0.1500]); set(obj,'YColor',[0 0 0])
obj     = findobj(all_obj,'XColor',[0.1500    0.1500    0.1500]); set(obj,'XColor',[0 0 0])
obj     = findobj(all_obj,'GridColor',[0.1500    0.1500    0.1500]); set(obj,'GridColor',[0 0 0])
obj     = findobj(all_obj,'MinorGridColor',[0.1500    0.1500    0.1500]); set(obj,'MinorGridColor',[0 0 0])

set(gcf,'units',journalUnits)
fig_pos = get(gcf,'position');
fig_w   = fig_pos(3); fig_h = fig_pos(4);
set(gcf,'Position', [fig_pos(1) fig_pos(2) scalingFactor*widthInUnits scalingFactor*fig_h/fig_w*widthInUnits],   ...
    'PaperSize',scalingFactor*[widthInUnits fig_h/fig_w*widthInUnits],       ...
    'Units',journalUnits,                                                    ...
    'Color','w',                                                             ...
    'PaperUnits',journalUnits,                                               ...
    'PaperPositionMode','auto',                                              ...
    'InvertHardcopy', 'off',                                                 ...
        'Renderer','opengl');%

set(findall(gcf,'type','Axes'),'layer','top');
%print(fname,'-dtiff','-r400')
print('Challenge1_2_performance.pdf','-dpdf','-r400')

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Plot 2-D cut of reconstruction examples
figure(2), set(gca,'LineWidth',2,'fontname','times','fontsize',12)

yref = 10;
t = tiledlayout(1,3,'TileSpacing','compact','Padding','compact');
fname = '../AE/mat/Challenge1_2_AE_performance.mat';
load(fname)
nexttile
pcolor(x/delta_i,2*z/delta_i,squeeze(origField(:,yref,:))'); axis equal tight
xlabel('$x/\delta_{\mathrm{inlet}}$', 'Interpreter','latex');
ylabel('$z/\delta_{\mathrm{inlet}}$', 'Interpreter','latex');
shading flat; cb = colorbar;
title(['DNS']);
ax = gca; op = ax.OuterPosition;
iw = 0.03; ih = 0.03; ix = max(0, min(1-iw, op(1)-0.006)); iy = max(0, min(1-ih, op(2)+op(4)+0.002)); 
annotation(gcf,'textbox',[ix iy iw ih],'String','\textbf{a)}','Interpreter','latex','EdgeColor','none', ...
    'HorizontalAlignment','left','VerticalAlignment','top');

nexttile
pcolor(x/delta_i,2*z/delta_i,squeeze(recField(:,yref,:))'); axis equal tight
shading flat;
xlabel('$x/\delta_{\mathrm{inlet}}$', 'Interpreter','latex');
title(['AE (12800 dimensions)']);
colorbar, caxis(cb.Limits)
ax = gca; op = ax.OuterPosition;
iw = 0.03; ih = 0.03; ix = max(0, min(1-iw, op(1)-0.006)); iy = max(0, min(1-ih, op(2)+op(4)+0.002)); 
annotation(gcf,'textbox',[ix iy iw ih],'String','\textbf{b)}','Interpreter','latex','EdgeColor','none', ...
    'HorizontalAlignment','left','VerticalAlignment','top');


fname = '../POD/mat/Challenge1_2_POD_performance.mat';
load(fname)
yref = 10;

nexttile
pcolor(x/delta_i,2*z/delta_i,squeeze(recField(:,yref,:))'); axis equal tight
shading flat;
xlabel('$x/\delta_{\mathrm{inlet}}$', 'Interpreter','latex');
title(['POD (400 modes)']);
colorbar, caxis(cb.Limits)
ax = gca; op = ax.OuterPosition;
iw = 0.03; ih = 0.03; ix = max(0, min(1-iw, op(1)-0.006)); iy = max(0, min(1-ih, op(2)+op(4)+0.002)); 
annotation(gcf,'textbox',[ix iy iw ih],'String','\textbf{c)}','Interpreter','latex','EdgeColor','none', ...
    'HorizontalAlignment','left','VerticalAlignment','top');

%---------------------------------------------------------------------%
% Figure formatting
set(groot, 'defaultAxesTickLabelInterpreter','latex');
set(groot, 'defaultLegendInterpreter','latex');
set(groot, 'defaultTextInterpreter','latex');
scalingFactor       = 2;
journalUnits        = 'inches';
widthInUnits        = 7;
journalFontSize     = 9;

set(findall(gcf,'type','Axes','-property','LineWidth'),'LineWidth',0.5); %0.035cm=1pt
set(findall(gcf,'-property','Interpreter'),'Interpreter','latex')
set(findall(gcf,'-property','TickLabelInterpreter'),'TickLabelInterpreter','latex')
set(findall(gcf,'-property','FontName'),'FontName','CMU Serif')
set(findall(gcf,'-property','FontSize'),'FontSize',scalingFactor*journalFontSize)
set(findall(gcf,'type','Axes'),'layer','top');
set(gcf,'PaperPositionMode','auto');

all_obj = findall(gcf);
obj     = findobj(all_obj,'ZColor',[0.1500    0.1500    0.1500]); set(obj,'ZColor',[0 0 0])
obj     = findobj(all_obj,'YColor',[0.1500    0.1500    0.1500]); set(obj,'YColor',[0 0 0])
obj     = findobj(all_obj,'XColor',[0.1500    0.1500    0.1500]); set(obj,'XColor',[0 0 0])
obj     = findobj(all_obj,'GridColor',[0.1500    0.1500    0.1500]); set(obj,'GridColor',[0 0 0])
obj     = findobj(all_obj,'MinorGridColor',[0.1500    0.1500    0.1500]); set(obj,'MinorGridColor',[0 0 0])

set(gcf,'units',journalUnits)
fig_pos = get(gcf,'position');
fig_w   = fig_pos(3); fig_h = fig_pos(4);
set(gcf,'Position', [fig_pos(1) fig_pos(2) scalingFactor*widthInUnits scalingFactor*fig_h/fig_w*widthInUnits],   ...
    'PaperSize',scalingFactor*[widthInUnits fig_h/fig_w*widthInUnits],       ...
    'Units',journalUnits,                                                    ...
    'Color','w',                                                             ...
    'PaperUnits',journalUnits,                                               ...
    'PaperPositionMode','auto',                                              ...
    'InvertHardcopy', 'off',                                                 ...
        'Renderer','opengl');%

set(findall(gcf,'type','Axes'),'layer','top');
%print(fname,'-dtiff','-r400')
print('Challenge1_2_reconstruction.png','-dpng','-r400')
