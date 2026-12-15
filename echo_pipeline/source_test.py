"""Once-only paired evaluation of the validation-selected CAMUS candidate."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import PROTOCOL_VERSION
from .describe import write_csv
from .dg import EdgeResidual, degrade, edge_loss, source_manifest
from .dg_train import source_frames
from .rf import sha256


@torch.no_grad()
def evaluate(root, run, device):
    manifest = json.loads((run / 'source_manifest.json').read_text())
    checkpoint = run / 'candidate.pt'
    ck = torch.load(checkpoint, map_location='cpu', weights_only=True)
    history = json.loads((run / 'history.json').read_text())
    best = min(history, key=lambda row: row['source_validation_edge_loss'])
    if (manifest != source_manifest(root, manifest['seed']) or
            ck['source_manifest_sha256'] != manifest['manifest_sha256'] or
            ck['protocol'] != PROTOCOL_VERSION or ck['target_data_used'] is not False or
            ck['epoch'] != best['epoch'] or ck['source_views'] != ['A2C','A4C']):
        raise ValueError('Checkpoint, source split or selection does not match')
    model = EdgeResidual(ck['residual_bound']).to(device)
    model.load_state_dict(ck['state_dict'])
    model.eval()
    rng = torch.Generator().manual_seed(manifest['seed']+2)
    rows = []
    for record in manifest['records']:
        if record['split'] != 'test':
            continue
        losses = []
        for y in source_frames(root, {'records':[record]}, 'test'):
            y = y.to(device)
            x = degrade(y, rng)
            pred = model(x)[0]
            losses.append([edge_loss(x,y).item(), edge_loss(pred,y).item(), edge_loss(model(y)[0],y).item()])
        before, after, clean = np.mean(losses, axis=0)
        rows.append(dict(patient=record['patient'], view=record['view'], frames=len(losses),
                         degraded_loss=before, enhanced_loss=after, clean_input_loss=clean))
    summary = dict(checkpoint_sha256=sha256(checkpoint), epoch=ck['epoch'],
                   manifest_sha256=manifest['manifest_sha256'], seed=manifest['seed']+2)
    for view in ck['source_views']:
        group = [r for r in rows if r['view']==view]
        summary[view] = dict(patients=len(group), improved=sum(int(r['enhanced_loss']<r['degraded_loss']) for r in group),
            **{key:float(np.mean([r[key] for r in group])) for key in
               ('degraded_loss','enhanced_loss','clean_input_loss')})
    write_csv(run/'source_test.csv',rows)
    (run/'source_summary.json').write_text(json.dumps(summary,indent=2))
    print(summary)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('run',type=Path)
    p.add_argument('--device',choices=['cuda','cpu'],default='cpu')
    a = p.parse_args()
    evaluate(a.root,a.run,a.device)
