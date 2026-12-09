import numpy as np, torch, cv2
from .models import cam_layer

def gradcam(model,arch,x,target=None):
    layer=cam_layer(model,arch); activ=[]
    handle=layer.register_forward_hook(lambda m,i,o: activ.append(o))
    try:
        with torch.enable_grad():
            x=x.detach().requires_grad_(True); logits=model(x); cls=int(logits[0].argmax()) if target is None else int(target); g=torch.autograd.grad(logits[0,cls],activ[0])[0]; cam=(g.mean((2,3),keepdim=True)*activ[0]).sum(1).relu()[0]; cam=cam.detach().cpu().numpy(); cam/=max(float(cam.max()),1e-8); return cam,cls
    finally: handle.remove()
def overlay(rgb,cam):
    h,w=rgb.shape[:2]; hm=cv2.resize(cam,(w,h)); heat=cv2.cvtColor(cv2.applyColorMap(np.uint8(hm*255),cv2.COLORMAP_JET),cv2.COLOR_BGR2RGB); return np.uint8(np.clip(rgb*.55+heat*.45,0,255))
