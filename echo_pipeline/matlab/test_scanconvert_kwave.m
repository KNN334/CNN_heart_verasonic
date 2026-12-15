function test_scanconvert_kwave(kwave_directory, output_directory)
% Synthetic known-position spot checks axis orientation and virtual apex.
if ~exist(output_directory,'dir'), mkdir(output_directory); end
radius_mm = 8.123 + (0:360)*0.2;
theta_deg = linspace(-45,45,181);
apex_depth_mm = 8.123;
[tt,rr] = meshgrid(theta_deg*pi/180,radius_mm);
xx = rr.*sin(tt);
zz = rr.*cos(tt)-apex_depth_mm;
envelope = exp(-((xx-12).^2+(zz-40).^2)/2);
valid = zz>=0;
sound_speed_m_s = 1540;
frame = 1; input_sha256 = 'synthetic'; protocol = '2026-12-15';
input_file = fullfile(output_directory,'synthetic_polar.mat');
output_file = fullfile(output_directory,'synthetic_cartesian.mat');
save(input_file,'envelope','valid','radius_mm','theta_deg','apex_depth_mm', ...
    'sound_speed_m_s','frame','input_sha256','protocol');
scanconvert_kwave(input_file,output_file,kwave_directory);
s = load(output_file);
[~,k] = max(s.envelope(:));
[iz,ix] = ind2sub(size(s.envelope),k);
assert(abs(s.x_mm(ix)-12)<0.4, 'Lateral location changed');
assert(abs(s.z_mm(iz)-40)<0.4, 'Virtual apex/axial location changed');
assert(all(s.envelope(~s.valid)==0),'Invalid support not zero');
assert(isequal(size(s.envelope),[numel(s.z_mm),numel(s.x_mm)]),'Axes transposed');
disp('PASS virtual-apex coordinate and validity checks');
end
