import base64
import cv2, numpy as np, torch
from PIL import Image
from .models import CLASSES
from .data import transform
from .interpret import gradcam,overlay

def encode(rgb):
    ok,b=cv2.imencode('.jpg',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)); return 'data:image/jpeg;base64,'+base64.b64encode(b).decode() if ok else None

def predict(rgb,model,arch,detector,fallback=False,cropped=False,cam=False,threshold=.5,return_image=True):
    tf=transform(arch)
    h,w=rgb.shape[:2]; gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY); view=rgb.copy() if return_image else None; boxes=[(0,0,w,h)] if cropped else detector.detectMultiScale(cv2.equalizeHist(gray),scaleFactor=1.1,minNeighbors=5,minSize=(30,30)); boxes=sorted(boxes,key=lambda b:int(b[2])*int(b[3]),reverse=True)[:8]; results=[]; heat=None
    for i,(x,y,bw,bh) in enumerate(boxes):
        x,y,bw,bh=map(int,(x,y,bw,bh)); pad=int(.08*max(bw,bh)) if not cropped else 0; x0,y0=max(0,x-pad),max(0,y-pad); x1,y1=min(w,x+bw+pad),min(h,y+bh+pad); crop=rgb[y0:y1,x0:x1]; t=tf(Image.fromarray(crop)).unsqueeze(0)
        with torch.inference_mode(): probs=model(t).softmax(1)[0].tolist()
        k=int(np.argmax(probs)); confidence=probs[k]; label=CLASSES[k] if confidence>=threshold else 'uncertain'; color=(42,220,145) if label!='uncertain' else (255,179,40); 
        if return_image:
            cv2.rectangle(view,(x,y),(x+bw-1,y+bh-1),color,2); cv2.putText(view,f'{i+1}: {label if label != "uncertain" else "Tidak yakin"} {confidence:.0%}',(x,max(15,y-6)),cv2.FONT_HERSHEY_SIMPLEX,.5,color,1,cv2.LINE_AA)
        results.append({'face':i+1,'label':label,'top_class':CLASSES[k],'confidence':confidence,'probabilities':dict(zip(CLASSES,probs)),'box':[x,y,bw,bh]})
        if i==0 and cam:
            hm,_=gradcam(model,arch,t,k); heat=encode(overlay(cv2.resize(crop,(240,240)),hm))
    return {'image':encode(view) if return_image else None,'width':w,'height':h,'faces':results,'gradcam':heat,'model':arch,'baseline':fallback}
