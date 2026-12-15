"""Recompute headline statistics from published tables using only Python 3.9+."""
import csv
import json
from math import isclose
from pathlib import Path
from statistics import mean, median

DATA = Path(__file__).resolve().parent / 'docs' / 'data'


def rows(name):
    with (DATA / (name + '.csv')).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def average(group, key):
    return mean(float(row[key]) for row in group if row[key] != '')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def measured():
    scans = {r['scan']: r for r in rows('uniform')}
    edges = {r['scan']: r for r in rows('edge')}
    require(scans.keys() == edges.keys() and len(scans) == 12, 'Missing scan')
    active = sorted(k for k, r in scans.items() if r['near_static'] == 'False')
    require(len(active) == 11 and sum(int(scans[k]['pairs']) for k in active) == 209,
            'Dynamic scan count')
    paired = rows('paired')
    reference = average([scans[k] for k in active], 'moco31_lateral_mm')
    for tag, table, method in [('uniform', scans, 'moco31'), ('edge', edges, 'moco31'),
                               ('edge_soft', edges, 'soft31')]:
        seq = [table[k] for k in active]
        x = average(seq, method + '_lateral_mm')
        z = average(seq, method + '_axial_mm')
        narrower = sum(float(table[k][method + '_lateral_mm']) <
                       float(scans[k]['moco31_lateral_mm']) for k in active)
        print(f'{tag}: lateral {x:.5f}, axial {z:.5f} mm, reduction {100*(1-x/reference):.2f}%,'
              f' narrower in {narrower}/{len(active)}')
        if tag == 'uniform':
            continue
        subset = [r for r in paired if r['scan'] in active and r['method'] == tag]
        by_scan = [[r for r in subset if r['scan'] == k] for k in active]
        for k, group in zip(active, by_scan):
            require(sorted(int(r['frame']) for r in group) == list(range(1, 21)), k)
            require(sum(int(r['common_vectors']) > 0 for r in group) == 19, k)
        count = sum(int(r['common_vectors']) for r in subset)
        print(f'  Common vectors {count}')
        for key in ['weak_db', 'strong_db', 'mepd_mm', 'baseline_ncc', 'variant_ncc']:
            print(f'  {key}: {mean(average(g, key) for g in by_scan):.5f}')
    averages = json.loads((DATA/'averages.json').read_text(encoding='utf8'))
    for label in ('a4c', 'dynamic'):
        subset = [r for r in rows('summary') if r['scan'] in active
                  and (label == 'dynamic' or r['view'] == 'A4C')]
        for key, expected in averages[label].items():
            require(isclose(average(subset, key), expected, abs_tol=1e-7), key)
        print(label, 'SSIM / MEPD (mm) relative to MoCo31')
        for method in ('standard', 'cnn'):
            print(method, *(round(average(subset, method+'_'+k+'_vs_moco31'), 4)
                            for k in ('ssim', 'mepd_mm')))


def point_targets():
    for aperture in ('uniform', 'edge'):
        points = rows(aperture + '_psf_metrics')
        trials = rows(aperture + '_psf_two_points')
        for method in ('comp31', 'soft31', 'cf31'):
            gaps = []
            for depth in (40, 70, 100, 120):
                group = [r for r in trials if float(r['depth_mm']) == depth
                         and r['method'] == method]
                require(len(group) == 46, 'Missing separation trial')
                require(all(int(r['resolved']) == (float(r['center_db']) <= -6)
                            for r in group), 'Valley classification')
                gaps.append(min(float(r['separation_mm']) for r in group if int(r['resolved'])))
            p = next(r for r in points if float(r['depth_mm']) == 100 and r['method'] == method)
            print(aperture, method, 'first separations (mm)', gaps,
                  '100 mm: width / sidelobe', round(float(p['lateral_fwhm_mm']), 4),
                  round(float(p['lateral_psl_db']), 2))


def clarity():
    frames = rows('clarity_frames')
    paired = rows('device_matches')
    accepted = {(r['scan'], r['frame']) for r in paired if r['device_slot']}
    require(len(paired) == 240 and len(accepted) == 32, 'Device pairing coverage')
    for r in paired:
        if r['device_slot']:
            require(float(r['best_corr']) >= .90 and r['mutual_best'] == '1' and
                    min(float(r[k]) for k in ('row_gap', 'column_gap')) >= .1,
                    'Ambiguous device match')
    require(all(((r['scan'], r['frame']) in accepted) == bool(int(r['matched']))
                for r in frames), 'Device frame mismatch')
    for row in rows('clarity_summary'):
        group, method = row['group'], row['method']
        sel = [r for r in frames if r['method'] == method and r['near_static'] == '0'
               and (group == 'dynamic' or r['scan'].startswith(group.split('_')[-1]+'-'))
               and (group != 'matched_A4C' or r['matched'] == '1')]
        scans = sorted({r['scan'] for r in sel})
        require(len(sel) == int(row['frames']) and len(scans) == int(row['sequences']),
                'Unexpected frame count')
        for key in ('lateral_mm', 'radial_mm', 'contrast_db', 'gcnr', 'transition_mm'):
            if row[key]:
                value = mean(average([r for r in sel if r['scan'] == k],key) for k in scans)
                require(isclose(value,float(row[key]),abs_tol=1e-7), group+' '+method+' '+key)
        if group == 'A4C':
            print(group, method, 'lateral mm / dB contrast / gCNR / transition mm',
                  *(round(float(row[k]), 4) for k in ('lateral_mm','contrast_db','gcnr','transition_mm')))
    for method in ('standard', 'cnn', 'comp31'):
        cases = [r for r in rows('cnn_pairs') if r['method'] == method
                 and 99 < float(r['radius_mm']) < 101]
        gap = min(float(r['arc_mm']) for r in cases if float(r['center_db']) <= -6)
        require(round(gap, 3) == 6.582, 'Double target arc')


def simulation():
    metrics = json.loads((DATA/'evaluation.json').read_text(encoding='utf8'))
    for table in ('test_frames', 'test_motion'):
        records = rows(table)
        require(len({r['case'] for r in records}) == 19, 'Test case count')
        for key, stats in metrics['metrics'].items():
            if key in records[0]:
                require(isclose(average(records, key), stats['mean'], abs_tol=1e-7), key)
                print(key, round(stats['mean'], 5))
    for curve in rows('curves'):
        sample = [r for r in rows('replicates') if r['omega_rad_s'] == curve['omega_rad_s']]
        require(len(sample) == 5, 'Missing disk replicate')
        for key in ('cnr_db', 'gcnr', 'mepe_mm', 'rave_pct'):
            if curve[key] != '':
                require(isclose(average(sample, key), float(curve[key]), abs_tol=1e-7), key)


def diffusion():
    axis = rows('lv_axis_camus')
    info = json.loads((DATA/'lv_axis_summary.json').read_text(encoding='utf8'))
    require(len(axis) == 188 and len({r['case'] for r in axis}) == 94, 'PCA cases')
    require(isclose(median(float(r['gray_error_deg']) for r in axis),
                    info['gray_error_deg']['median']), 'PCA angle')
    for key in ('aligned_error_deg', 'original_error_deg'):
        value = median(float(r[key]) for r in axis if r['phase']=='ES')
        require(isclose(value, info['ES'][key]['median']), key)
    frames = rows('diffusion_clarity_frames')
    qc = rows('diffusion_probe_qc')
    for m, count in [('comp31', 30), ('diffusion', 32)]:
        mask = [r for r in qc if r['method']==m]
        require(len(mask)==60 and sum(int(r['major_components'])>=2 for r in mask)==count,
                'Segmentation fragmentation')
    for entry in rows('diffusion_clarity_summary'):
        sel = [r for r in frames if r['method']==entry['method'] and
               (entry['scan']=='A4C' or r['scan']==entry['scan'])]
        require(len(sel) == int(entry['frames']) == len({(r['scan'],r['frame']) for r in sel}),
                'Missing measured frames')
        for key in ('transition_mm','contrast_db','gcnr','abs_midpoint_shift_mm',
                    'residual_step_mae','gray_mae'):
            require(isclose(average(sel,key),float(entry[key]),abs_tol=1e-7),key)
    changes = rows('diffusion_changes')
    require(len(changes)==120 and all(float(r['max_abs_gray'])<=12 for r in changes),
            'Gray cap')
    test = rows('diffusion_camus_test')
    ids = set(range(76,95))
    require({int(r['case']) for r in test}==ids and len(test)==190, 'Test split')
    for stat in rows('diffusion_camus_summary'):
        def per_case(method):
            sel = [r for r in test if r['method']==method]
            require(len(sel)==38 and {(int(r['case']),r['phase']) for r in sel}==
                    {(n,p) for n in ids for p in ('ED','ES')}, 'Paired test phases')
            return [average([r for r in sel if int(r['case'])==n],stat['metric']) for n in sorted(ids)]
        a, b = per_case(stat['method']), per_case(stat['reference'])
        require(isclose(mean(a),float(stat['mean']),abs_tol=1e-9) and
                isclose(mean(a)-mean(b),float(stat['paired_delta']),abs_tol=1e-9),
                'Test paired mean')
        if stat['method']=='diffusion':
            print('CAMUS', stat['metric'], 'mean',round(mean(a),6),'change',round(mean(a)-mean(b),6))
    points = rows('diffusion_points')
    for level in ('-6','-18'):
        for m, first in [('comp31',6.25),('unsharp',6.),('diffusion',6.25)]:
            for k in (('1','2','3') if m=='diffusion' else ('0',)):
                sel = [r for r in points if (r['method'],r['level_db'],r['noise_set'])==(m,level,k)]
                require(len(sel)==26 and min(float(r['gap_mm']) for r in sel if r['dip_db']
                                            and float(r['dip_db'])<=-6)==first, 'Point separation')


if __name__ == '__main__':
    measured()
    clarity()
    point_targets()
    simulation()
    diffusion()
    print('Published table checks passed.')
