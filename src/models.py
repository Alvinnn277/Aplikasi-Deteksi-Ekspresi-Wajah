import torch
from torch import nn
CLASSES = ['angry','disgust','fear','happy','neutral','sad','surprise']
MEAN, STD = 0.504349941064255, 0.2547192798754395
class MLP(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Flatten(),nn.Linear(2304,512),nn.ReLU(),nn.Dropout(.3),nn.Linear(512,256),nn.ReLU(),nn.Dropout(.3),nn.Linear(256,7))
    def forward(self,x): return self.net(x)
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__(); layers=[]
        for a,b in [(1,32),(32,64),(64,128)]: layers.extend([nn.Conv2d(a,b,3,padding=1),nn.ReLU(),nn.Conv2d(b,b,3,padding=1),nn.ReLU(),nn.MaxPool2d(2)])
        self.features=nn.Sequential(*layers); self.classifier=nn.Sequential(nn.Flatten(),nn.Linear(4608,256),nn.ReLU(),nn.Dropout(0),nn.Linear(256,7))
    def forward(self,x): return self.classifier(self.features(x))
class AdvancedCNN(nn.Module):
    """8 convolution layers; spatial downsampling, BN, dropout, GAP."""
    def __init__(self,bn=True,dropout=.3):
        super().__init__(); layers=[]
        for i,(a,b) in enumerate([(1,24),(24,48),(48,96),(96,128)]):
            for j in range(2):
                layers.append(nn.Conv2d(a if j==0 else b,b,3,padding=1,bias=not bn));
                if bn: layers.append(nn.BatchNorm2d(b))
                layers.append(nn.ReLU())
            if i<3: layers.append(nn.MaxPool2d(2))
            if dropout: layers.append(nn.Dropout2d(dropout/3))
        self.features=nn.Sequential(*layers); self.classifier=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(128,128),nn.ReLU(),nn.Dropout(dropout),nn.Linear(128,7))
    def forward(self,x): return self.classifier(self.features(x))
class TransferCNN(nn.Module):
    def __init__(self,pretrained=False,freeze=True,dropout=.3):
        super().__init__(); from torchvision.models import resnet18,ResNet18_Weights
        self.backbone=resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        if freeze:
            for p in self.backbone.parameters(): p.requires_grad=False
        self.freeze=freeze; self.backbone.fc=nn.Sequential(nn.Dropout(dropout),nn.Linear(512,7))
    def train(self,mode=True):
        super().train(mode)
        if mode and self.freeze: self.backbone.eval(); self.backbone.fc.train()
        return self
    def forward(self,x): return self.backbone(x)
def build(arch,config=None,pretrained=False):
    c=config or {}
    if arch=='MLP': return MLP()
    if arch=='CNN_sederhana': return SimpleCNN()
    if arch=='advanced': return AdvancedCNN(c.get('bn',True),c.get('dropout',.3))
    if arch=='resnet18': return TransferCNN(pretrained,c.get('freeze',True),c.get('dropout',.3))
    raise ValueError(arch)
def load_model(path,arch=None,device='cpu'):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    if 'state_dict' in ck:
        arch=ck['arch']; config=ck['config']; state=ck['state_dict']
        if ck.get('classes')!=CLASSES: raise ValueError('Urutan kelas tidak kompatibel')
    else: config={}; state=ck
    if arch is None: raise ValueError('Arsitektur checkpoint baseline diperlukan')
    model=build(arch,config); model.load_state_dict(state); return model.to(device).eval(),arch

def cam_layer(model,arch):
    if arch=='resnet18': return model.backbone.layer4[-1].conv2
    if arch in ('advanced','CNN_sederhana'): return [m for m in model.features.modules() if isinstance(m,nn.Conv2d)][-1]
    raise ValueError('Grad-CAM tidak tersedia untuk MLP')
