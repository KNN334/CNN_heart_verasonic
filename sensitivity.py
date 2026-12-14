"""Check unlabelled input conventions on a prespecified frame from each A4C scan."""
import h5py
import numpy as np

from evaluate import OUT, compare, save_csv
from inference import ROOT, Reconstructor


def main():
    model = Reconstructor()
    with h5py.File(ROOT/'author/data/data_iq_3dw.h5') as h:
        demo = h['data'][:]
    with h5py.File(ROOT/'author/data/data_iq_ref.h5') as h:
        demo_ref = h['data'][:]
    samples = [('author_demo', demo, demo_ref)]
    for p in sorted(OUT.glob('*_A4C/iq.npz')):
        with np.load(p) as f:
            samples.append((p.parent.name, f['input_iq'][0], f['moco31'][0]))
    rows = []
    for name, x, ref in samples:
        scale = abs(demo).mean()/abs(x).mean()
        variants = dict(standard=x.mean(0), released_input=model.predict(x),
                        conjugate=model.predict(x.conj()), reverse=model.predict(x[::-1]),
                        reverse_conjugate=model.predict(x[::-1].conj()),
                        match_demo_mean=model.predict(x*scale))
        row = dict(scan=name, frame=1, gain_to_demo_mean=float(scale))
        row.update({k: float(compare(v, ref)) for k,v in variants.items()})
        print(row,flush=True)
        rows.append(row)
    save_csv(OUT/'sensitivity.csv', rows)


if __name__ == '__main__':
    main()
