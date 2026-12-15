function scanconvert_kwave(input_file, output_file, kwave_directory)
% Scan conversion of linear envelope, including the rear virtual apex.
% Output rows are physical depth z, columns are lateral x, units mm.
% k-Wave scanConversion is called without modifications.
addpath(kwave_directory);
assert(exist('scanConversion','file') == 2, 'k-Wave scanConversion missing');
s = load(input_file, 'envelope', 'valid', 'radius_mm', 'theta_deg', ...
    'apex_depth_mm', 'sound_speed_m_s', 'frame', 'input_sha256', 'protocol');
r = double(s.radius_mm(:));
theta = double(s.theta_deg(:));
dr = mean(diff(r));
assert(all(abs(diff(r) - dr) < 1e-6), 'Nonuniform radial sampling');
assert(isequal(size(s.envelope), [numel(r),numel(theta)]), 'Polar axes mismatch');
% k-Wave starts at r=dr. Resample from the actual noninteger radial origin.
radial_axis = (1:ceil(r(end)/dr))' * dr;
scan_lines = interp1(r, double(s.envelope), radial_axis, 'linear', 0).';
support_lines = interp1(r, double(s.valid), radial_axis, 'linear', 0).';
axial_extent_mm = radial_axis(end);
lateral_extent_mm = 2*r(end)*max(abs(sind(theta)));
nz = ceil(axial_extent_mm/dr) + 1;
nx = ceil(lateral_extent_mm/dr) + 1;
image_size_m = [axial_extent_mm,lateral_extent_mm]/1000;
% dt is a synthetic radial-grid interval, not the original RF interval.
dt = 2*dr/1000/s.sound_speed_m_s;
env_all = scanConversion(scan_lines, theta, image_size_m, ...
    s.sound_speed_m_s, dt, [nz,nx]);
valid_all = scanConversion(support_lines, theta, image_size_m, ...
    s.sound_speed_m_s, dt, [nz,nx]);
z_all = linspace(0, axial_extent_mm, nz) - s.apex_depth_mm;
keep = z_all >= 0;
z_mm = z_all(keep);
x_mm = linspace(-lateral_extent_mm/2, lateral_extent_mm/2, nx);
envelope = env_all(keep,:);
valid = valid_all(keep,:) > 1-1e-6;
envelope(~valid) = 0;
frame = s.frame;
input_sha256 = s.input_sha256;
protocol = s.protocol;
conversion = 'k-Wave scanConversion, bilinear, virtual-apex radial resampling';
synthetic_dt_s = dt;
input_shape = size(s.envelope);
output_shape = size(envelope);
invalid_fraction = 1-mean(valid(:));
save(output_file, 'envelope', 'valid', 'z_mm', 'x_mm', 'frame', ...
    'input_sha256', 'protocol', 'conversion', 'synthetic_dt_s', ...
    'input_shape', 'output_shape', 'invalid_fraction', '-v7');
if ismember('method',who('-file',input_file))
    source = load(input_file,'method');
    method = source.method;
    save(output_file,'method','-append');
end
end
