import time, random, json
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
from sklearn.metrics import accuracy_score,f1_score
from .models import build,CLASSES
from .data import loader

def seed_all(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
@torch.inference_mode()
def evaluate(model,dl,device):
    model.eval(); ys=[]; ps=[]; losses=0; n=0
    for x,y in dl:
        x,y=x.to(device),y.to(device); logits=model(x); losses+=nn.functional.cross_entropy(logits,y,reduction='sum').item(); n+=len(y); ys.extend(y.cpu().tolist()); ps.append(logits.softmax(1).cpu().numpy())
    y=np.array(ys); probs=np.concatenate(ps); pred=probs.argmax(1)
    return {'loss':losses/n,'accuracy':accuracy_score(y,pred),'macro_f1':f1_score(y,pred,labels=range(7),average='macro',zero_division=0),'weighted_f1':f1_score(y,pred,average='weighted',zero_division=0),'y':y,'pred':pred,'probs':probs}
def train(name,arch,c,df,root,out,device,epochs=25,workers=2,seed=42,patience=6):
    seed_all(seed); out=Path(out); (out/'models').mkdir(parents=True,exist_ok=True); (out/'logs').mkdir(exist_ok=True)
    done=out/'logs'/f'{name}_complete.json'
    path=out/'models'/f'{name}.pt'
    if done.exists() and path.exists():
        prior=json.loads(done.read_text())
        if prior.get('config')==json.dumps(c,sort_keys=True) and prior.get('max_epochs')==epochs and prior.get('seed')==seed:
            print('Reuse completed run:',name,flush=True); return prior
        raise ValueError(f'Konfigurasi {name} berubah; gunakan folder output baru.')
    model=build(arch,c,pretrained=arch=='resnet18').to(device)
    batch=c.get('batch',128); tr=loader(df,root,arch,'train',batch,workers,c.get('augment',True),seed); va=loader(df,root,arch,'val',batch,workers)
    counts=df[df.split=='train'].label.value_counts().reindex(CLASSES).to_numpy(); weights=torch.tensor(np.sqrt(counts.sum()/(7*counts)),dtype=torch.float32,device=device); weights/=weights.mean()
    lossfn=nn.CrossEntropyLoss(weight=weights if c.get('weighted',True) else None); opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=c.get('lr',.001),weight_decay=c.get('weight_decay',.0001)); sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=.5,patience=2)
    best=-1.; logs=[]; path=out/'models'/f'{name}.pt'; start=time.time(); bad=0
    for ep in range(1,epochs+1):
        model.train(); loss=0.; correct=0; n=0
        for x,y in tr:
            x,y=x.to(device),y.to(device); opt.zero_grad(set_to_none=True); logits=model(x); l=lossfn(logits,y); l.backward(); opt.step(); loss+=l.item()*len(y); n+=len(y); correct+=(logits.argmax(1)==y).sum().item()
        v=evaluate(model,va,device); sched.step(v['macro_f1']); row={'epoch':ep,'train_loss_weighted':loss/n,'train_accuracy':correct/n,'val_loss_unweighted':v['loss'],'val_accuracy':v['accuracy'],'val_macro_f1':v['macro_f1'],'lr':opt.param_groups[0]['lr']}; logs.append(row)
        if v['macro_f1']>best:
            best=v['macro_f1']; best_ep=ep; bad=0; torch.save({'arch':arch,'config':c,'classes':CLASSES,'state_dict':{k:t.detach().cpu() for k,t in model.state_dict().items()},'val_macro_f1':float(best),'epoch':ep},path)
        else: bad+=1
        pd.DataFrame(logs).to_csv(out/'logs'/f'{name}.csv',index=False); print(name,ep,round(v['macro_f1'],4),flush=True)
        if bad>=patience: break
    result={'name':name,'arch':arch,'config':json.dumps(c,sort_keys=True),'val_macro_f1':best,'best_epoch':best_ep,'seconds':time.time()-start,'parameters':sum(p.numel() for p in model.parameters()),'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'path':str(path)}

    result.update(max_epochs=epochs,seed=seed); done.write_text(json.dumps(result,indent=2)); return result
