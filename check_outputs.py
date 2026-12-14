"""Check the stored results against the raw manifest, including MATLAB parity."""
import hashlib
import json

import numpy as np
from PIL import Image
from scipy.io import loadmat

from evaluate import METHODS, OUT, compare
from inference import MODEL, ROOT
from report import read_csv


def main():
    if not __debug__:
        raise RuntimeError("Run without Python -O so that checks are enabled")
    assert hashlib.sha256(MODEL.read_bytes()).hexdigest() == (
        "1313b3c5632f6d437ebc3b741e58af402609357edc90762162757411e16251a6")
    page = (OUT/"index.html").read_text(encoding="utf8")
    data = json.loads(page.split('const data=',1)[1].split(';\nconst el=',1)[0])
    scans = {p.stem for p in (ROOT/'原始数据').glob('*.mat')}
    assert scans == {r["summary"]["scan"] for r in data["records"]}
    assert scans == {r['scan'] for r in read_csv(OUT/'summary.csv')}
    total = pairs = count = 0
    for rec in data['records']:
        summary = rec['summary']
        folder = OUT/summary['scan']
        meta = json.loads((folder/'metadata.json').read_text(encoding="utf8"))
        assert summary['scan']+'.mat' == meta['source']
        assert sorted(meta['rf_slot_order_inferred']) == list(range(1,summary['frames']+1))
        assert rec['frames'] == read_csv(folder/'frames.csv')
        assert len(rec['frames']) == summary['frames']
        assert len(rec['pairs']) == len(rec['vectors']) == summary['pairs']
        mat = loadmat(folder/'reconstruction.mat')
        with np.load(folder/'iq.npz') as iq:
            np.testing.assert_array_equal(iq['slot'],meta['rf_slot_order_inferred'])
            np.testing.assert_array_equal(iq['slot'],mat['rf_slot'][0])
            np.testing.assert_array_equal(iq['input_iq'],mat['input_iq'].transpose(3,2,0,1))
            np.testing.assert_allclose(iq['standard'],iq['input_iq'].mean(1),rtol=1e-6)
            for m in METHODS:
                assert np.isfinite(iq[m]).all()
                np.testing.assert_array_equal(iq[m], mat[m].transpose(2,0,1))
            for i, row in enumerate(rec['frames']):
                assert int(row['rf_slot']) == iq['slot'][i]
                for m in ('standard','cnn'):
                    a = compare(mat[m][:,:,i], mat['moco31'][:,:,i])
                    assert abs(a-float(row[m+'_ssim_vs_moco31'])) < 1e-6
                with Image.open(folder/f'bmode_{i+1:02d}.png') as im:
                    assert im.size == (4*rec['size'][0],rec['size'][1])
                    im.verify()
                total += 1
        if not meta['near_static']:
            assert rec['pairs'] == read_csv(folder/'pairs.csv')
            assert len(rec['pairs']) == summary['frames']-1
            for i,p in enumerate(rec['pairs']):
                use = mat['common_valid'][:,:,i].astype(bool)
                assert use.sum() == len(rec['vectors'][i]) == int(p['common_vectors'])
                for m in ('standard','cnn'):
                    dx,dz = [mat[m+'_'+k][:,:,i][use]-mat['moco31_'+k][:,:,i][use]
                             for k in ('dx_mm','dz_mm')]
                    assert abs(np.hypot(dx,dz).mean()-float(p[m+'_mepd_mm_vs_moco31'])) < 1e-6
                pairs += 1
                count += int(use.sum())
        else:
            assert 'common_valid' not in mat and not rec['pairs']
    report = dict(scans=len(scans), frames=total, pairs=pairs, common_vectors=count,
                  model_sha256_verified=True, matlab_iq_equal=True,
                  recomputed_local_ssim_mepd=True, png_integrity=True)
    print(json.dumps(report, indent=2))
    (OUT/'verification.json').write_text(json.dumps(report, indent=2),encoding='utf8')


if __name__ == '__main__':
    main()
