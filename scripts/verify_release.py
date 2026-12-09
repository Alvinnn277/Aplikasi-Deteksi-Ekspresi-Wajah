"""Offline release checks: metrics, manifest, all checkpoints, optional FER ZIP samples.
Run from any directory with the project's Python environment. No training or downloads.
"""
import argparse
import hashlib
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from src.models import CLASSES, load_model
from src.data import transform


def verify(dataset=None):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    report = ROOT / 'reports/uas'
    manifest = pd.read_csv(ROOT / 'data/split_manifest.csv')
    assert manifest.split.value_counts().to_dict() == {'train':24220,'val':2692,'test':7178}
    assert set(manifest.label) == set(CLASSES)
    assert not manifest.path.duplicated().any()
    expected_y = manifest.loc[manifest.split == 'test', 'label'].map(CLASSES.index).to_numpy()
    summary = pd.read_csv(report / 'logs/test_comparison.csv')
    for row in summary.itertuples():
        with np.load(report / f'logs/predictions_{row.model}.npz', allow_pickle=False) as d:
            y, pred, probs = d['y'], d['pred'], d['probs']
            assert np.array_equal(y, expected_y), row.model
            assert probs.shape == (7178, 7) and np.isfinite(probs).all()
            assert np.allclose(probs.sum(axis=1), 1, atol=1e-6)
            assert np.array_equal(pred, probs.argmax(axis=1))
            vals = [accuracy_score(y,pred), f1_score(y,pred,labels=range(7),average='macro',zero_division=0), f1_score(y,pred,average='weighted',zero_division=0)]
            assert np.allclose(vals,[row.accuracy,row.macro_f1,row.weighted_f1],atol=1e-12)
            print(f'{row.model}: accuracy={vals[0]:.6f}; macro_F1={vals[1]:.6f}; weighted_F1={vals[2]:.6f} — OK')
    selection = json.loads((report/'selection.json').read_text())
    candidates = pd.read_csv(report/'validation_comparison.csv')
    eligible = candidates[candidates.name.isin(['CNN_sederhana','advanced_full','resnet18_feature','resnet18_finetune'])]
    assert eligible.loc[eligible.val_macro_f1.idxmax(),'name'] == selection['name']
    assert selection['name'] == 'resnet18_finetune'
    final = torch.load(ROOT/'models/best_model.pt',map_location='cpu',weights_only=True)
    original = torch.load(ROOT/'models/experiments/resnet18_finetune.pt',map_location='cpu',weights_only=True)
    assert final['arch'] == original['arch'] == 'resnet18'
    assert final['classes'] == original['classes'] == CLASSES
    assert final['config'] == original['config']
    assert final['val_macro_f1'] == selection['val_macro_f1']
    assert final['state_dict'].keys() == original['state_dict'].keys()
    assert all(torch.equal(v,original['state_dict'][k]) for k,v in final['state_dict'].items())
    print('Selected checkpoint equals fine-tuning state_dict — OK')
    checkpoints = list((ROOT/'models').glob('*.pt')) + list((ROOT/'models/experiments').glob('*.pt'))
    for path in sorted(checkpoints):
        baseline = path.stem if path.stem in ['MLP','CNN_sederhana'] else None
        m, arch = load_model(path,baseline)
        assert all(torch.isfinite(x).all() for x in m.state_dict().values())
        with torch.inference_mode():
            x = torch.zeros((1,3,112,112) if arch=='resnet18' else (1,1,48,48))
            assert m(x).shape == (1,7) and torch.isfinite(m(x)).all()
        print(f'{path.relative_to(ROOT)} — OK')
    if dataset:
        m,arch = load_model(ROOT/'models/best_model.pt')
        test = manifest[manifest.split=='test'].reset_index(drop=True)
        ids = np.linspace(0,len(test)-1,32,dtype=int)
        with ZipFile(dataset) as z:
            rel = manifest.path.str.split('/Dataset_ekstrak/').str[-1]
            assert set(rel).issubset(set(z.namelist()))
            with np.load(report/'logs/predictions_resnet18_finetune.npz',allow_pickle=False) as d:
                saved = d['probs'][ids]
            batch=[]
            for i in ids:
                name=test.path.iloc[i].split('/Dataset_ekstrak/')[-1]
                with Image.open(io.BytesIO(z.read(name))) as im:
                    batch.append(transform(arch)(im.convert('L')))
            with torch.inference_mode(): current=m(torch.stack(batch)).softmax(1).numpy()
            assert np.array_equal(current.argmax(1),saved.argmax(1))
            assert np.allclose(current,saved,atol=2e-4,rtol=2e-3)
            print(f'Dataset manifest paths and 32 test samples: max probability difference {np.max(np.abs(current-saved)):.8f} — OK')
    print('SHA256 best_model.pt:',hashlib.sha256((ROOT/'models/best_model.pt').read_bytes()).hexdigest())
    print('Release checks passed. HTTP/browser/webcam checks are separate.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,help='Optional original FER-2013 dataset ZIP')
    verify(p.parse_args().dataset)
