'use strict';
const $ = id => document.getElementById(id);
const SVG = 'http://www.w3.org/2000/svg';
const CAM_INTERVAL = 2000, MIN_GAP = 50, TARGET_INTERVAL = 180;
let stream = null, active = false, generation = 0, timer = null, mode = 'webcam';
let pending = null, lastCam = -Infinity, lastResult = null, lastUpdate = null, uploadFile = null;
function clearHeat(text = 'Visualisasi belum diaktifkan.') {
  $('heat').hidden = true; $('heat').removeAttribute('src'); $('heatStatus').textContent = text;
}
function clearResults() {
  lastResult = null; lastUpdate = null; $('overlay').replaceChildren(); $('result').hidden = true;
  $('result').removeAttribute('src'); $('faces').textContent = 'Belum ada wajah.';
  $('placeholder').hidden = false; $('stats').hidden = true; clearHeat();
}
function stop() {
  active = false; generation++; clearTimeout(timer);
  if (pending) pending.abort(); pending = null;
  if (stream) stream.getTracks().forEach(t => t.stop()); stream = null;
  $('video').srcObject = null; $('live').hidden = true; $('overlay').replaceChildren();
  $('start').disabled = false; $('stop').disabled = true; $('liveHint').hidden = true;
  lastCam = -Infinity; lastUpdate = null;
  if (mode === 'webcam') clearResults();
}
function setMode(next) {
  if (next === mode) return;
  stop(); mode = next; uploadFile = null; $('file').value = ''; clearResults();
  $('modeWebcam').setAttribute('aria-pressed', String(mode === 'webcam'));
  $('modeUpload').setAttribute('aria-pressed', String(mode === 'upload'));
  $('webcamControls').hidden = mode !== 'webcam'; $('uploadControls').hidden = mode !== 'upload';
  $('inputTitle').textContent = mode === 'webcam' ? 'Video langsung' : 'Hasil gambar';
  $('camHint').textContent = mode === 'webcam' ? 'Saat aktif, heatmap wajah terbesar diperbarui paling cepat setiap 2 detik. Nonaktifkan jika inferensi terasa berat.' : 'Menampilkan area yang berkontribusi pada prediksi wajah terbesar dari gambar.';
  $('status').textContent = mode === 'webcam' ? 'Siap. Mulai webcam.' : 'Siap. Pilih gambar.';
}
function labelFor(face) { return face.confidence >= Number($('threshold').value) ? face.top_class : 'Tidak meyakinkan'; }
function drawOverlay(d) {
  const svg = $('overlay'); svg.replaceChildren();
  if (!d.width || !d.height) return;
  svg.setAttribute('viewBox', `0 0 ${d.width} ${d.height}`);
  for (const f of d.faces) {
    const [x,y,w,h] = f.box, good = f.confidence >= Number($('threshold').value);
    const color = good ? '#2adc91' : '#ffb328';
    const rect = document.createElementNS(SVG,'rect');
    Object.entries({x,y,width:w,height:h,fill:'none',stroke:color,'stroke-width':2}).forEach(([k,v])=>rect.setAttribute(k,v));
    const text = document.createElementNS(SVG,'text');
    Object.entries({x:Math.max(2,Math.min(x,d.width-170)),y:Math.max(14,y-5),fill:color,'font-size':Math.max(12,d.width/40),'font-weight':'600',stroke:'#172639','stroke-width':2,'paint-order':'stroke'}).forEach(([k,v])=>text.setAttribute(k,v));
    text.textContent = `${f.face}: ${labelFor(f)} ${(f.confidence*100).toFixed(0)}%`;
    svg.append(rect,text);
  }
}
function renderFaces(d) {
  const faces = $('faces'); faces.replaceChildren();
  if (!d.faces.length) faces.textContent = 'Tidak ada wajah terdeteksi.';
  for (const f of d.faces) {
    const box=document.createElement('div'); box.className='face';
    const title=document.createElement('strong'); title.textContent=`Wajah ${f.face}: ${labelFor(f)} (${(f.confidence*100).toFixed(1)}%)`; box.append(title);
    for (const [k,v] of Object.entries(f.probabilities)) {
      const row=document.createElement('div'); row.className='bar'; const a=document.createElement('span'); a.textContent=k;
      const track=document.createElement('div'); track.className='track'; const fill=document.createElement('div'); fill.className='fill'; fill.style.width=(v*100)+'%';track.append(fill);
      const b=document.createElement('span');b.textContent=(v*100).toFixed(1)+'%';row.append(a,track,b);box.append(row);
    } faces.append(box);
  }
}
function display(d, live, requestedCam, elapsed) {
  lastResult = d; $('placeholder').hidden = true;
  if (live) drawOverlay(d);
  else { $('result').src=d.image; $('result').hidden=false; }
  renderFaces(d);
  if (!$('cam').checked) clearHeat();
  else if (!d.faces.length) clearHeat('Tidak ada wajah untuk divisualisasikan.');
  else if (requestedCam) {
    if (d.gradcam) { $('heat').src=d.gradcam; $('heat').hidden=false; $('heatStatus').textContent=live?'Heatmap dari frame analisis terakhir yang menggunakan Grad-CAM.':'Heatmap dari gambar yang diunggah.'; }
    else clearHeat('Heatmap tidak tersedia.');
  } else if ($('heat').hidden) $('heatStatus').textContent='Menunggu pembaruan Grad-CAM…';
  $('status').textContent=`${d.faces.length} wajah · ${d.model}`;
  if (live) {
    const now=performance.now(); const hz=lastUpdate===null?null:1000/(now-lastUpdate);lastUpdate=now;
    $('stats').textContent=`Analisis ${d.width} × ${d.height} px · Respons ${Math.round(elapsed)} ms${hz===null?'':` · Pembaruan prediksi ${hz.toFixed(1)}/detik`} (bukan FPS kamera)`;
    $('stats').hidden=false;
  }
}
async function send(blob, crop, token, live, wantCam) {
  const controller = new AbortController(); pending=controller;
  const fd = new FormData();fd.append('image',blob,'frame.jpg');fd.append('cropped',String(crop));fd.append('cam',String(wantCam));fd.append('threshold',$('threshold').value);fd.append('return_image',String(!live));
  const start=performance.now();
  try {
    const r=await fetch('/api/predict',{method:'POST',body:fd,signal:controller.signal}); const d=await r.json();
    if (!r.ok) throw Error(d.error||'Gagal memproses gambar');
    if(token===generation) display(d,live,wantCam,performance.now()-start);
  } finally {if(pending===controller) pending=null;}
}
async function tick(token) {
  if (!active||token!==generation) return;
  const start=performance.now();
  try {
    const v=$('video'), c=$('canvas');
    if(v.videoWidth&&v.readyState>=2) {
      c.width=Math.min(v.videoWidth,Number($('quality').value));c.height=Math.round(v.videoHeight*c.width/v.videoWidth);
      c.getContext('2d').drawImage(v,0,0,c.width,c.height);
      const blob=await new Promise(resolve=>c.toBlob(resolve,'image/jpeg',.8));
      if(!active||token!==generation) return;
      const wantCam=$('cam').checked&&performance.now()-lastCam>=CAM_INTERVAL;
      if(blob) {if(wantCam)lastCam=performance.now();await send(blob,false,token,true,wantCam);}
    }
  } catch(e) {if(token===generation&&e.name!=='AbortError') {$('status').textContent=e.message;$('overlay').replaceChildren();$('faces').textContent='Prediksi belum tersedia.';$('stats').hidden=true;clearHeat('Analisis gagal.');lastResult=null;}}
  if(active&&token===generation)timer=setTimeout(()=>tick(token),Math.max(MIN_GAP,TARGET_INTERVAL-(performance.now()-start)));
}
$('modeWebcam').onclick=()=>setMode('webcam');$('modeUpload').onclick=()=>setMode('upload');
$('start').onclick=async()=>{
  stop();const token=generation;$('start').disabled=true;$('stop').disabled=false;$('status').textContent='Meminta izin kamera…';
  try {
    if(!navigator.mediaDevices)throw Error('Webcam memerlukan localhost/HTTPS');
    const s=await navigator.mediaDevices.getUserMedia({video:{width:{ideal:640},height:{ideal:480},frameRate:{ideal:30,max:30}},audio:false});
    if(token!==generation){s.getTracks().forEach(t=>t.stop());return;}
    stream=s;$('video').srcObject=s;$('live').hidden=false;$('placeholder').hidden=true;
    await $('video').play();if(token!==generation)return;
    active=true;$('liveHint').hidden=false;$('status').textContent='Kamera aktif. Menunggu prediksi…';tick(token);
  }catch(e){if(token===generation){stop();$('status').textContent='Kamera gagal: '+e.message;}}
};
$('stop').onclick=()=>{stop();$('status').textContent='Kamera dihentikan.';};
async function analyzeUpload() {
  if(mode!=='upload'||!uploadFile)return;
  generation++;const token=generation;if(pending)pending.abort();clearResults();$('status').textContent='Menganalisis gambar…';
  try{await send(uploadFile,$('cropped').checked,token,false,$('cam').checked);}catch(e){if(token===generation&&e.name!=='AbortError')$('status').textContent=e.message;}
}
$('file').onchange=e=>{const f=e.target.files[0];if(f){uploadFile=f;analyzeUpload();}e.target.value='';};
$('cropped').onchange=analyzeUpload;
$('threshold').oninput=()=>{$('thresholdValue').textContent=Math.round(Number($('threshold').value)*100)+'%';if(lastResult){renderFaces(lastResult);if(mode==='webcam')drawOverlay(lastResult);}};
$('threshold').onchange=()=>{if(mode==='upload')analyzeUpload();};
$('cam').onchange=()=>{lastCam=-Infinity;if(!$('cam').checked)clearHeat();else $('heatStatus').textContent='Menunggu pembaruan Grad-CAM…';if(mode==='upload')analyzeUpload();};
window.addEventListener('pagehide',()=>{stop();uploadFile=null;});
