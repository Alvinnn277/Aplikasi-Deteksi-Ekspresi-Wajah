from pathlib import Path
import zipfile, hashlib
import pandas as pd, numpy as np, torch
from PIL import Image
from torch.utils.data import Dataset,DataLoader
from torchvision import transforms as T
from .models import CLASSES,MEAN,STD
ROOT=Path(__file__).resolve().parents[1]
def prepare(zip_path,root,manifest=ROOT/'data/split_manifest.csv'):
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(manifest); df['relpath']=df.path.str.split('/Dataset_ekstrak/').str[-1]
    assert not df.relpath.duplicated().any() and set(df.label)==set(CLASSES)
    assert df.split.value_counts().to_dict()=={'train':24220,'test':7178,'val':2692}
    assert all(p.split('/')[0]==('test' if s=='test' else 'train') and p.split('/')[1]==l for p,s,l in zip(df.relpath,df.split,df.label))
    with zipfile.ZipFile(zip_path) as z:
        names=set(z.namelist()); missing=set(df.relpath)-names
        if missing: raise ValueError(f'{len(missing)} path hilang: {list(missing)[:3]}')
        for name in df.relpath:
            target=root/name
            if not target.exists(): target.parent.mkdir(parents=True,exist_ok=True); target.write_bytes(z.read(name))
    return df.reset_index(drop=True)
def audit(df,root):
    hashes={s:set() for s in ('train','val','test')}; counts={s:0 for s in hashes}
    for row in df.itertuples():
        with Image.open(Path(root)/row.relpath) as im:
            if im.size!=(48,48): raise ValueError(row.relpath)
            h=hashlib.sha256(im.convert('L').tobytes()).hexdigest()
        hashes[row.split].add(h); counts[row.split]+=1
    result={'counts':counts,'unique_pixel_hashes':{s:len(h) for s,h in hashes.items()},'overlap':{a+'_'+b:len(hashes[a]&hashes[b]) for a,b in [('train','val'),('train','test'),('val','test')]}}
    if any(result['overlap'].values()): raise ValueError(f'Kebocoran split: {result}')
    return result
def transform(arch,augment=False):
    ops=[T.Grayscale(1)]
    if augment: ops += [T.RandomHorizontalFlip(),T.RandomAffine(12,translate=(.08,.08),scale=(.9,1.1),fill=128)]
    if arch=='resnet18': return T.Compose(ops+[T.Resize((112,112)),T.Grayscale(3),T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])])
    return T.Compose(ops+[T.Resize((48,48)),T.ToTensor(),T.Normalize([MEAN],[STD])])
class FER(Dataset):
    def __init__(self,df,root,arch,augment=False,angle=0,shift=0,cache=None):
        self.df=df.reset_index(drop=True); self.root=Path(root); self.tf=transform(arch,augment); self.angle=angle; self.shift=shift; self.cache=cache
    def __len__(self): return len(self.df)
    def __getitem__(self,i):
        row=self.df.iloc[i]
        if self.cache is not None: im=Image.fromarray(self.cache[row.relpath])
        else:
            with Image.open(self.root/row.relpath) as f: im=f.convert('L')
        if self.angle: im=im.rotate(self.angle,resample=Image.Resampling.BILINEAR,fillcolor=128)
        if self.shift: im=im.transform(im.size,Image.Transform.AFFINE,(1,0,-self.shift,0,1,0),resample=Image.Resampling.BILINEAR,fillcolor=128)
        return self.tf(im),CLASSES.index(row.label)
def loader(df,root,arch,split,batch=128,workers=2,augment=False,seed=42,angle=0,shift=0):
    ds=FER(df[df.split==split],root,arch,augment,angle,shift)
    return DataLoader(ds,batch_size=batch,shuffle=split=='train',num_workers=workers,pin_memory=torch.cuda.is_available(),generator=torch.Generator().manual_seed(seed),persistent_workers=workers>0)
