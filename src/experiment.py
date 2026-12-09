import json, argparse, platform
from pathlib import Path
import pandas as pd, torch
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .data import prepare,audit,ROOT,loader
from .train import train,evaluate
from .models import load_model,CLASSES
from .analysis import evaluate_suite
BASE={'bn':True,'dropout':.3,'weighted':True,'augment':True,'lr':.001,'batch':128,'weight_decay':.0001}
def run(dataset,work,out,mode='full',workers=2):
    out=Path(out); out.mkdir(parents=True,exist_ok=True); device='cuda' if torch.cuda.is_available() else 'cpu'; print('Device:',device,flush=True); torch.set_num_threads(min(4,torch.get_num_threads())); df=prepare(dataset,work); quality=audit(df,work); (out/'audit.json').write_text(json.dumps(quality,indent=2)); (out/'run_info.json').write_text(json.dumps({'mode':mode,'device':device,'torch':torch.__version__,'python':platform.python_version(),'seed':42,'selection':'validation macro-F1 only'},indent=2)); df.groupby(['split','label']).size().unstack().to_csv(out/'class_counts.csv')
    if mode=='smoke':
        sub=pd.concat([g.sample(min(len(g),80 if s=='train' else 15),random_state=42) for (s,l),g in df[df.split!='test'].groupby(['split','label'])]); row=train('smoke_advanced','advanced',BASE,sub,work,out,device,1,workers); pd.DataFrame([row]).to_csv(out/'smoke.csv',index=False); return
    if mode=='baseline':
        return evaluate_suite([('MLP','MLP',ROOT/'models/MLP.pt'),('CNN_sederhana','CNN_sederhana',ROOT/'models/CNN_sederhana.pt')],'CNN_sederhana',df,work,out,device,workers)
    configs=[dict(BASE),dict(BASE,lr=.0003),dict(BASE,dropout=.5),dict(BASE,lr=.0003,dropout=.5)]
    tuning=[train(f'tune_{i+1}','advanced',c,df,work,out,device,8,workers,patience=8) for i,c in enumerate(configs)]; pd.DataFrame(tuning).to_csv(out/'tuning.csv',index=False); c=json.loads(max(tuning,key=lambda r:r['val_macro_f1'])['config']); main=train('advanced_full','advanced',c,df,work,out,device,25,workers); ablations=[train('ablation_no_'+k,'advanced',dict(c,**{k:v}),df,work,out,device,25,workers) for k,v in [('bn',False),('dropout',0.),('augment',False),('weighted',False)]]; pd.DataFrame([main]+ablations).assign(delta_vs_full=lambda x:x.val_macro_f1-main['val_macro_f1']).to_csv(out/'ablation_validation.csv',index=False)
    transfer=train('resnet18_feature','resnet18',dict(BASE,freeze=True,batch=64,lr=.001),df,work,out,device,15,workers)
    fine=train('resnet18_finetune','resnet18',dict(BASE,freeze=False,batch=64,lr=.0001),df,work,out,device,15,workers)
    trained=[main,*ablations,transfer,fine]; eligible=[main,transfer,fine]; baseline=[]
    for n in ('MLP','CNN_sederhana'):
        m,a=load_model(ROOT/'models'/f'{n}.pt',n,device); v=evaluate(m,loader(df,work,a,'val',128,workers),device); baseline.append({'name':n,'arch':a,'path':str(ROOT/'models'/f'{n}.pt'),'val_macro_f1':v['macro_f1']})
    pd.DataFrame(baseline+trained).to_csv(out/'validation_comparison.csv',index=False); selected=max(eligible+[baseline[1]],key=lambda r:r['val_macro_f1']); (out/'selection.json').write_text(json.dumps(selected,indent=2)); model,a=load_model(selected['path'],selected['arch']); ck={'arch':a,'config':json.loads(selected.get('config','{}')),'classes':CLASSES,'state_dict':model.state_dict(),'val_macro_f1':float(selected['val_macro_f1'])}; torch.save(ck,out/'models'/'best_model.pt')
    candidates=[(r['name'],r['arch'],r['path']) for r in baseline+eligible]; result=evaluate_suite(candidates,selected['name'],df,work,out,device,workers)
    for r in trained:
        hist=pd.read_csv(out/'logs'/f"{r['name']}.csv"); fig,ax=plt.subplots(1,2,figsize=(10,4)); ax[0].plot(hist.epoch,hist.train_accuracy,label='train accuracy'); ax[0].plot(hist.epoch,hist.val_accuracy,label='val accuracy'); ax[0].plot(hist.epoch,hist.val_macro_f1,label='val F1'); ax[0].legend(); ax[1].plot(hist.epoch,hist.train_loss_weighted,label='train weighted'); ax[1].plot(hist.epoch,hist.val_loss_unweighted,label='val unweighted'); ax[1].legend(); fig.tight_layout(); fig.savefig(out/'figures'/f"training_{r['name']}.png",dpi=140); plt.close(fig)
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--dataset',required=True); p.add_argument('--work',default='data/extracted'); p.add_argument('--out',default='runs/full'); p.add_argument('--mode',choices=['full','smoke','baseline'],default='full'); p.add_argument('--workers',type=int,default=2); a=p.parse_args(); run(a.dataset,a.work,a.out,a.mode,a.workers)
