function fig = view_reconstruction(filename, frame, showMotion)
%VIEW_RECONSTRUCTION 离线比较四种心脏超声重建结果。
%   view_reconstruction                          默认显示第一组 A4C 的首帧
%   view_reconstruction('results/scan02_A4C', 8)
%   view_reconstruction('results/scan01_A4C/reconstruction.mat', 8, false)
%   第二个参数是从 1 开始的重建帧序号，与原始 RF 缓冲槽号分别显示。
%   第三个参数控制是否显示下一帧的位移。所有箭头统一放大 4 倍。

if nargin < 1 || isempty(filename)
    records = dir(fullfile(fileparts(mfilename('fullpath')), 'results', '*_A4C', 'reconstruction.mat'));
    assert(~isempty(records), '未找到 A4C 重建结果');
    filename = records(1).folder;
end
if nargin < 2 || isempty(frame)
    frame = 1;
end
if nargin < 3
    showMotion = true;
end
if isfolder(filename)
    filename = fullfile(filename, 'reconstruction.mat');
end
if ~isfile(filename)
    error('view_reconstruction:MissingFile', '未找到重建结果 %s', filename);
end
methods = {'standard', 'cnn', 'comp31', 'moco31'};
labels = {'3 角相干复合', '3 角复数 CNN', '31 角相干复合', '31 角相位补偿复合'};
required = [methods, {'theta_rad', 'radius_mm', 'x_axis_mm', 'z_axis_mm', 'rf_slot'}];
if ~all(ismember(required, who('-file', filename)))
    error('view_reconstruction:WrongFile', '请选择结果目录中的 reconstruction.mat。');
end
data = load(filename, '-mat');
nFrames = numel(data.rf_slot);
validateattributes(frame, {'numeric'}, {'scalar','integer','>=',1,'<=',nFrames});
frame = double(frame);
[folder, ~] = fileparts(filename);
[~, scan] = fileparts(folder);

% 与 evaluate.py 一致，先在极坐标线性包络上插值，再做对数压缩。
[X, Z] = meshgrid(data.x_axis_mm, data.z_axis_mm);
theta = atan2(X, Z);
radius = hypot(X, Z);
gain = 4;
drawMotion = showMotion && frame < nFrames && isfield(data, 'common_valid');
if drawMotion
    use = logical(data.common_valid(:,:,frame));
    note = sprintf('第 %d 至 %d 帧位移放大 %d 倍，共同有效点 %d 个', ...
        frame, frame+1, gain, nnz(use));
elseif ~showMotion
    note = '位移显示已关闭';
elseif frame == nFrames
    note = '末帧无后续位移';
else
    note = '此序列未计算位移';
end

fig = figure('Color', 'white', 'Name', '心脏超声离线重建', 'NumberTitle', 'off', ...
    'Units', 'normalized', 'Position', [0.1, 0.06, 0.8, 0.84]);
layout = tiledlayout(fig, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
colormap(fig, gray(256));
heading = sprintf('%s   |   重建帧 %d/%d   |   RF 槽号 %d', ...
    scan, frame, nFrames, data.rf_slot(frame));
title(layout, {heading, ['各图独立归一化，动态范围 60 dB   |   ' note]}, ...
    'Interpreter', 'none');
for i = 1:numel(methods)
    key = methods{i};
    env = double(abs(data.(key)(:,:,frame)));
    amp = interp2(data.theta_rad, data.radius_mm, env, theta, radius, 'linear', 0);
    relative = amp ./ max(max(env(:)), realmin);
    db = 20 * log10(max(relative, 1e-3));
    ax = nexttile(layout);
    imagesc(ax, data.x_axis_mm, data.z_axis_mm, db, [-60 0]);
    axis(ax, 'image');
    set(ax, 'YDir', 'reverse');
    title(ax, labels{i});
    xlabel(ax, '横向位置 (mm)');
    ylabel(ax, '深度 (mm)');
    if drawMotion && any(use(:))
        dx = data.([key '_dx_mm'])(:,:,frame);
        dz = data.([key '_dz_mm'])(:,:,frame);
        hold(ax, 'on');
        quiver(ax, data.x_mm(use), data.z_mm(use), gain*dx(use), gain*dz(use), ...
            0, 'Color', [0.05 0.95 0.85], 'LineWidth', 1.1, 'MaxHeadSize', 0.6);
        hold(ax, 'off');
    end
end
end
