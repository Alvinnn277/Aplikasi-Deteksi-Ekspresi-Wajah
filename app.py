from pathlib import Path
from threading import Lock
import os, time
import cv2, numpy as np, torch
from PIL import Image, UnidentifiedImageError
from flask import Flask, render_template, request, jsonify
from src.models import load_model, CLASSES
from src.data import transform
from src.inference import predict
ROOT=Path(__file__).resolve().parent
app=Flask(__name__); app.config['MAX_CONTENT_LENGTH']=5*1024*1024
MODEL_PATH=ROOT/'models/best_model.pt'; fallback=not MODEL_PATH.exists()
if fallback: MODEL_PATH=ROOT/'models/CNN_sederhana.pt'
torch.set_num_threads(min(4,torch.get_num_threads())); model,arch=load_model(MODEL_PATH,'CNN_sederhana' if fallback else None); tf=transform(arch); lock=Lock(); detector=cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml')
if detector.empty(): raise RuntimeError('Haar cascade tidak tersedia')

@app.get('/')
def index(): return render_template('index.html',arch=arch,baseline=fallback)
@app.post('/api/predict')
def api():
    try:
        file=request.files.get('image');
        if file is None: return jsonify(error='Citra tidak ditemukan'),400
        with Image.open(file.stream) as im:
            if im.width*im.height>12000000: return jsonify(error='Resolusi terlalu besar'),400
            im=im.convert('RGB'); im.thumbnail((960,720)); rgb=np.asarray(im)
        threshold=float(request.form.get('threshold',.5));
        if not 0<=threshold<=1: return jsonify(error='Threshold tidak valid'),400
        start=time.perf_counter()
        with lock:
            result=predict(rgb,model,arch,detector,fallback,request.form.get('cropped')=='true',request.form.get('cam')=='true',threshold,return_image=request.form.get('return_image','true')!='false')
        result['processing_ms']=round((time.perf_counter()-start)*1000,1)
        return jsonify(result)
    except (ValueError,UnidentifiedImageError,OSError): return jsonify(error='Citra atau parameter tidak valid'),400
@app.errorhandler(413)
def too_large(e): return jsonify(error='Ukuran unggahan maksimal 5 MB'),413
if __name__=='__main__': app.run(host='127.0.0.1',port=int(os.getenv('PORT','5000')),debug=False,threaded=True)
