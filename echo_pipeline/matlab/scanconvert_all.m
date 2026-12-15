function scanconvert_all(root, kwave_directory)
% Process all complete method sequences with identical geometry.
cases = dir(fullfile(root,'*','*','stage2_raw','run.json'));
assert(~isempty(cases),'No reconstructions found');
for c = 1:numel(cases)
    base = fileparts(cases(c).folder);
    run = jsondecode(fileread(fullfile(base, 'stage2_raw','run.json')));
    assert(isempty(run.frame_limit),'Incomplete sequence. Run all frames first.');
    for j = 1:numel(run.methods)
        method = run.methods{j};
        dest = fullfile(base,'stage3_scanconv',method);
        if ~exist(dest,'dir'), mkdir(dest); end
        for i = 1:run.metadata.frames
            name = sprintf('frame_%04d.mat',i);
            src = fullfile(base,'stage2_raw',method,name);
            s = load(src,'frame','input_sha256','method','protocol');
            assert(s.frame==i && strcmp(s.method,method) && strcmp(s.protocol,run.protocol) ...
                && strcmp(s.input_sha256,run.metadata.input_sha256),'Frame provenance mismatch');
            scanconvert_kwave(src,fullfile(dest,name),kwave_directory);
        end
    end
end
end
