# SDXL manga panel generation on Kaggle (2 GPUs). Writes /kaggle/working/manga.zip
import os, json, time, threading, subprocess, urllib.request, zipfile
RAW = 'https://raw.githubusercontent.com/wevertomsilvarecuperacao-sudo/postagem-direta/main/k3d/manga/'
W = '/kaggle/working'; OUTD = W + '/manga'; os.makedirs(OUTD, exist_ok=True)
def log(*a):
    s = time.strftime('%H:%M:%S ') + ' '.join(str(x) for x in a); print(s, flush=True); open(W + '/log.txt', 'a').write(s + '\n')
P = json.loads(urllib.request.urlopen(RAW + 'prompts.json?t=%d' % time.time()).read().decode())
subprocess.run('pip install -q -U diffusers accelerate >/dev/null 2>&1', shell=True)
import torch
from diffusers import StableDiffusionXLPipeline
SUF = ', black and white Japanese seinen manga panel art, inked with a G-pen, crisp tapered lines, solid spot blacks, screentone shading, high contrast, dramatic cinematic composition, detailed background, original characters'
NEG = 'color, colour, text, letters, words, speech bubble, watermark, signature, logo, blurry, 3d render, photo, deformed hands, extra fingers, panel borders'
jobs = [(k, i, p) for k, v in P.items() for i, p in enumerate(v)]
jobs = [j for j in jobs if not os.path.exists('%s/%s_%02d.png' % (OUTD, j[0], j[1]))]
lock = threading.Lock()
def worker(dev):
    pipe = StableDiffusionXLPipeline.from_pretrained('stabilityai/stable-diffusion-xl-base-1.0', torch_dtype=torch.float16, variant='fp16', use_safetensors=True).to(dev)
    pipe.set_progress_bar_config(disable=True)
    while True:
        with lock:
            if not jobs: return
            k, i, p = jobs.pop(0)
        t = time.time()
        g = torch.Generator(dev).manual_seed(1000 + i * 7 + len(k))
        img = pipe(p + SUF, negative_prompt=NEG, width=768, height=1344, num_inference_steps=30, guidance_scale=6.5, generator=g).images[0]
        img.save('%s/%s_%02d.png' % (OUTD, k, i))
        log('img', k, i, '%.1fs' % (time.time() - t))
n = torch.cuda.device_count(); log('gpus', n, 'jobs', len(jobs))
th = [threading.Thread(target=worker, args=('cuda:%d' % d,)) for d in range(max(1, n))]
[x.start() for x in th]; [x.join() for x in th]
with zipfile.ZipFile(W + '/manga.zip', 'w') as z:
    for f in sorted(os.listdir(OUTD)): z.write(OUTD + '/' + f, f)
log('MANGA DONE', len(os.listdir(OUTD)))
