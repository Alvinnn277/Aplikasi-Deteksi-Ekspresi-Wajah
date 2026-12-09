from pathlib import Path
import numpy as np,pandas as pd, torch
from PIL import Image
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from scipy.stats import spearmanr
from .models import CLASSES,load_model
from .data import loader,transform
from .train import evaluate
from .interpret import gradcam,overlay

def metrics_only(r): return {k:float(r[k]) for k in ('loss','accuracy','macro_f1','weighted_f1')}
def evaluate_suite(candidates,selected,df,root,out,device,workers=2):
    out=Path(out); figs=out/'figures'; logs=out/'logs'; figs.mkdir(parents=True,exist_ok=True); logs.mkdir(exist_ok=True); rows=[]; allres={}
    for name,arch,path in candidates:
        model,arch=load_model(path,arch,device); r=evaluate(model,loader(df,root,arch,'test',128,workers),device); allres[name]=r; rows.append({'model':name,**metrics_only(r)}); cr=pd.DataFrame(classification_report(r['y'],r['pred'],labels=range(7),target_names=CLASSES,output_dict=True,zero_division=0)).T; cr.to_csv(logs/f'classification_{name}.csv'); cm=confusion_matrix(r['y'],r['pred'],labels=range(7)); pd.DataFrame(cm,index=CLASSES,columns=CLASSES).to_csv(logs/f'confusion_{name}.csv'); np.savez_compressed(logs/f'predictions_{name}.npz',y=r['y'],pred=r['pred'],probs=r['probs'])
        fig,ax=plt.subplots(figsize=(7,6)); mat=cm/np.maximum(cm.sum(1,keepdims=True),1); im=ax.imshow(mat,vmin=0,vmax=1,cmap='Blues'); ax.set_xticks(range(7),CLASSES,rotation=45,ha='right'); ax.set_yticks(range(7),CLASSES); ax.set(xlabel='Prediksi',ylabel='Aktual',title=name+' — confusion matrix (recall)')
        for i in range(7):
            for j in range(7): ax.text(j,i,f'{mat[i,j]:.2f}',ha='center',va='center',color='white' if mat[i,j]>.55 else 'black',fontsize=8)
        fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(figs/f'confusion_{name}.png',dpi=140); plt.close(fig)
    pd.DataFrame(rows).to_csv(logs/'test_comparison.csv',index=False)
    name,arch,path=next(x for x in candidates if x[0]==selected); model,arch=load_model(path,arch,device); r=allres[name]; test=df[df.split=='test'].reset_index(drop=True); cr=pd.DataFrame(classification_report(r['y'],r['pred'],labels=range(7),target_names=CLASSES,output_dict=True,zero_division=0)).T.loc[CLASSES]; counts=pd.crosstab(df.label,df.split).reindex(CLASSES); bias=counts.join(cr[['precision','recall','f1-score']]); bias.to_csv(logs/'class_bias.csv'); rho,p=spearmanr(bias.train,bias['f1-score']); pd.DataFrame([{'spearman_train_count_vs_f1':rho,'p_exploratory':p,'n_classes':7,'recall_gap':bias.recall.max()-bias.recall.min()}]).to_csv(logs/'bias_summary.csv',index=False)
    cm=confusion_matrix(r['y'],r['pred'],labels=range(7)); pairs=[{'actual':CLASSES[i],'predicted':CLASSES[j],'count':int(cm[i,j]),'rate_within_actual':float(cm[i,j]/max(cm[i].sum(),1))} for i in range(7) for j in range(7) if i!=j]; pd.DataFrame(pairs).sort_values('rate_within_actual',ascending=False).to_csv(logs/'confused_pairs.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,4)); ax.bar(CLASSES,bias['f1-score']); ax.set(ylim=(0,1),ylabel='F1 per kelas',title='Bias performa antar kelas'); ax.tick_params(axis='x',rotation=35); fig.tight_layout(); fig.savefig(figs/'class_bias.png',dpi=140); plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,4)); ax.scatter(bias.train,bias['f1-score'])
    for cl,row in bias.iterrows(): ax.annotate(cl,(row.train,row['f1-score']),fontsize=8)
    ax.set(xlabel='Jumlah training',ylabel='F1 test',title='Jumlah data vs performa (eksploratif)'); fig.tight_layout(); fig.savefig(figs/'count_vs_f1.png',dpi=140); plt.close(fig)
    conditions=[('original',0,0),('roll_-15',-15,0),('roll_+15',15,0),('shift_-4',0,-4),('shift_+4',0,4)]; pose=[]; pc=[]
    for label,angle,shift in conditions:
        v=r if label=='original' else evaluate(model,loader(df,root,arch,'test',128,workers,angle=angle,shift=shift),device); pose.append({'condition':label,**metrics_only(v),'delta_macro_f1':v['macro_f1']-r['macro_f1'],'prediction_agreement':float(np.mean(v['pred']==r['pred']))}); fs=f1_score(v['y'],v['pred'],labels=range(7),average=None,zero_division=0); pc.extend({'condition':label,'class':cl,'f1':f} for cl,f in zip(CLASSES,fs))
    pd.DataFrame(pose).to_csv(logs/'pose_proxy.csv',index=False); pd.DataFrame(pc).to_csv(logs/'pose_per_class.csv',index=False); fig,ax=plt.subplots(figsize=(8,4)); ax.bar([p['condition'] for p in pose],[p['macro_f1'] for p in pose]); ax.set(ylim=(0,1),ylabel='Macro F1',title='Robustness rotasi bidang citra dan translasi'); fig.tight_layout(); fig.savefig(figs/'pose_proxy.png',dpi=140); plt.close(fig)
    errors=np.flatnonzero(r['y']!=r['pred']); ordered=errors[np.argsort(-r['probs'][errors].max(1))]; picked=[]; seen=set()
    for i in ordered:
        if r['y'][i] not in seen: picked.append(i); seen.add(r['y'][i])
        if len(picked)==5: break
    picked=(picked+[i for i in ordered if i not in picked])[:5]; records=[]
    fig,axs=plt.subplots(max(1,len(picked)),2,figsize=(6,2.5*max(1,len(picked))),squeeze=False)
    for j,i in enumerate(picked):
        with Image.open(Path(root)/test.iloc[i].relpath) as im: im=im.convert('L')
        rgb=np.asarray(im.convert('RGB')); x=transform(arch)(im).unsqueeze(0).to(device); cam,_=gradcam(model,arch,x); axs[j,0].imshow(rgb); axs[j,1].imshow(overlay(rgb,cam)); true=CLASSES[r['y'][i]]; pred=CLASSES[r['pred'][i]]; conf=float(r['probs'][i].max()); axs[j,0].set_title('Aktual: '+true); axs[j,1].set_title(f'Pred: {pred} ({conf:.2f})'); records.append({'path':test.iloc[i].relpath,'true':true,'predicted':pred,'confidence':conf,'review_hypothesis':'Periksa kesamaan ciri ekspresi, pose, oklusi, kualitas citra, kemungkinan label ambigu; verifikasi visual manual.'})
        for a in axs[j]: a.axis('off')
    fig.tight_layout(); fig.savefig(figs/'five_errors_gradcam.png',dpi=150); plt.close(fig); pd.DataFrame(records).to_csv(logs/'five_errors.csv',index=False)
    return pd.DataFrame(rows)
