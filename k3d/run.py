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
    log('mode manga only: stop'); raise SystemExit(0)
get('engine.py', K + '/engine.py'); get('list.txt', K + '/list.txt')
keys = [k.strip() for k in open(K + '/list.txt') if k.strip()]
for k in keys:
    get('stories/%s.json' % k, K + '/stories/%s.json' % k); get('timing/%s.json' % k, K + '/timing/%s.json' % k)
BL = '/kaggle/tmp/blender/blender'
if not os.path.exists(BL):
    for url in ('https://download.blender.org/release/Blender5.3/blender-5.3.1-linux-x64.tar.xz',
                'https://mirrors.ocf.berkeley.edu/blender/release/Blender5.3/blender-5.3.1-linux-x64.tar.xz',
                'https://ftp.halifax.rwth-aachen.de/blender/release/Blender5.3/blender-5.3.1-linux-x64.tar.xz'):
        try:
            log('download', url); subprocess.run(['wget', '-q', '-O', '/kaggle/tmp/bl.tar.xz', url], check=True); break
        except Exception as e:
            log('fail', e)
    subprocess.run('cd /kaggle/tmp && tar xf bl.tar.xz && mv blender-5.3.1-linux-x64 blender && rm bl.tar.xz', shell=True, check=True)
subprocess.run('apt-get install -y -qq libegl1 libgl1 libxi6 libxxf86vm1 libxfixes3 libxrender1 libxkbcommon0 libsm6 >/dev/null 2>&1', shell=True)
log(subprocess.run('nvidia-smi --query-gpu=name,memory.total --format=csv,noheader', shell=True, capture_output=True, text=True).stdout.strip())
done = set(f.split('_3d')[0] for f in os.listdir(OUT) if f.endswith('_3d.mp4'))
def render(key, extra, gpu, frm=None):
    d = '%s/fr_%s' % (K, key)
    cmd = [BL, '-b', '--python', K + '/engine.py', '--', key, d] + extra
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    return r, d
MODE = ['cycles']
t = time.time(); r, d = render(keys[0], MODE + ['from', '300', 'to', '305'], 0)
log('probe', 'sec total %.1f' % (time.time() - t), 'files', len(os.listdir(d)) if os.path.isdir(d) else 0, r.stderr[-300:] if r.returncode else '')
log([l for l in r.stdout.splitlines() if 'OPTIX' in l or 'CUDA' in l or 'Device' in l][-5:])
shutil.rmtree(d, ignore_errors=True)
q = [k for k in keys if k not in done]; lock = threading.Lock()
def worker(gpu):
    while True:
        with lock:
            if not q or time.time() - T0 > LIMIT: return
            k = q.pop(0)
        t = time.time(); r, d = render(k, MODE, gpu)
        fr = sorted(f for f in os.listdir(d) if f.startswith('f_')) if os.path.isdir(d) else []
        if not fr:
            log('FAIL', k, r.stderr[-600:]); continue
        meta = json.load(open(d + '/meta.json'))
        o = '%s/%s_3d.mp4' % (OUT, k)
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(meta['fps']), '-start_number', fr[0][2:6],
                        '-i', d + '/f_%04d.jpg', '-vf', 'fps=30,format=yuv420p', '-c:v', 'libx264', '-crf', '17', '-preset', 'medium', o])
        shutil.copy(d + '/meta.json', '%s/%s_3d_meta.json' % (OUT, k)); shutil.rmtree(d, ignore_errors=True)
        log('DONE', k, 'frames', len(fr), 'min %.1f' % ((time.time() - t) / 60))
ng = max(1, len([l for l in subprocess.run('nvidia-smi -L', shell=True, capture_output=True, text=True).stdout.splitlines() if l.strip()]))
th = [threading.Thread(target=worker, args=(g,)) for g in range(ng)]
[x.start() for x in th]; [x.join() for x in th]
log('ALL DONE', sorted(os.listdir(OUT)))
