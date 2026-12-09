import io, unittest
import numpy as np,torch
from PIL import Image
from src.models import build,load_model
from src.interpret import gradcam
import cv2
from pathlib import Path
from src.inference import predict
try:
    from app import app
except ModuleNotFoundError as e:
    if e.name != "flask": raise
    app=None
torch.set_num_threads(4)
class Tests(unittest.TestCase):
    def test_models(self):
        for arch in ('MLP','CNN_sederhana','advanced','resnet18'):
            m=build(arch).eval(); x=torch.randn(1,3,112,112) if arch=='resnet18' else torch.randn(1,1,48,48); self.assertEqual(tuple(m(x).shape),(1,7))
            if arch!='MLP': self.assertTrue(np.isfinite(gradcam(m,arch,x)[0]).all())
    def test_inference(self):
        model,arch=load_model(Path(__file__).resolve().parents[1]/'models/CNN_sederhana.pt','CNN_sederhana'); detector=cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml'); im=np.full((64,64,3),128,np.uint8)
        for crop in (True,False):
            d=predict(im,model,arch,detector,True,crop,True,.5); self.assertEqual(len(d['faces']),int(crop)); self.assertTrue(d['image'])
            if crop: self.assertAlmostEqual(sum(d['faces'][0]['probabilities'].values()),1,places=5);self.assertTrue(d['gradcam'])
    def test_webcam_metadata_only(self):
        root=Path(__file__).resolve().parents[1]
        final=root/'models/best_model.pt'
        model,arch=load_model(final if final.exists() else root/'models/CNN_sederhana.pt',None if final.exists() else 'CNN_sederhana')
        detector=cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml')
        im=np.random.default_rng(42).integers(0,256,(72,96,3),dtype=np.uint8)
        full=predict(im,model,arch,detector,False,True,True,.5)
        light=predict(im,model,arch,detector,False,True,False,.5,return_image=False)
        self.assertEqual(full['faces'],light['faces']);self.assertIsNone(light['image']);self.assertIsNone(light['gradcam'])
        self.assertEqual((light['width'],light['height']),(96,72))
        heat=predict(im,model,arch,detector,False,True,True,.5,return_image=False)
        self.assertTrue(heat['gradcam']);self.assertIsNone(heat['image'])
    @unittest.skipIf(app is None,"Flask tidak tersedia di lingkungan verifikasi")
    def test_app(self):
        c=app.test_client(); self.assertEqual(c.get('/').status_code,200); self.assertEqual(c.post('/api/predict').status_code,400)
        for crop in ('true','false'):
            f=io.BytesIO(); Image.new('RGB',(64,64),'gray').save(f,format='PNG');f.seek(0);r=c.post('/api/predict',data={'image':(f,'image.png'),'cropped':crop,'cam':'true'}); self.assertEqual(r.status_code,200);d=r.json;self.assertEqual(len(d['faces']),int(crop=='true'))
            if crop=='true':self.assertAlmostEqual(sum(d['faces'][0]['probabilities'].values()),1,places=5);self.assertTrue(d['gradcam'])
if __name__=='__main__': unittest.main()
