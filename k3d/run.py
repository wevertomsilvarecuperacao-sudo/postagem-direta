# Kaggle runner: renders k3d stories with Blender on GPU. Outputs in /kaggle/working/out
import os, subprocess, time, json, urllib.request, shutil, threading
T0 = time.time(); LIMIT = float(os.environ.get('K3D_HOURS', '10.5')) * 3600
RAW = 'https://raw.githubusercontent.com/wevertomsilvarecuperacao-sudo/postagem-direta/main/k3d/'
W = '/kaggle/working'; K = '/kaggle/tmp/k3d'; OUT = W + '/out'
os.makedirs(K + '/stories', exist_ok=True); os.makedirs(K + '/timing', exist_ok=True); os.makedirs(OUT, exist_ok=True)
LOG = open(W + '/log.txt', 'a')
def log(*a):
    s = time.strftime('%H:%M:%S ') + ' '.join(str(x) for x in a); print(s, flush=True); LOG.write(s + '\n'); LOG.flush()
def get(p, dst):
    urllib.request.urlretrieve(RAW + p + '?t=%d' % time.time(), dst)
if os.environ.get('K3D_MANGA', '1') == '1':
    exec(urllib.request.urlopen(RAW + 'manga/gen.py?t=%d' % time.time()).read().decode(), {'__name__': '__main__'})
    import gc, torch; gc.collect(); torch.cuda.empty_cache()
MODEF = urllib.request.urlopen(RAW + 'mode.txt?t=%d' % time.time()).read().decode().strip()
if MODEF == 'manga':
    log('mode manga only: done')
else:
    exec(urllib.request.urlopen(RAW + 'run3d.py?t=%d' % time.time()).read().decode(), globals())
