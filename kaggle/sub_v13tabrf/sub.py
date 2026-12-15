# CASMI26 submission notebook (v13tabrf): v13tabra unchanged except overlay casmi26-v13td and CASMI_FPS=1 = the PR-2 FPS step at lam .75 (library-familiarity prior on the top-20 database rows, slot-preserving; RESULTS 2026-11-05 03:46:32 stamp, shipping gate opened by the 2026-11-06 19:33:29 board read, R = .2522)
# candidate DB from PubChem/COCONUT; no internet.
import os, sys, glob, subprocess, shutil
def find_dir(slug, marker):
    hits = sorted(glob.glob(f'/kaggle/input/**/{slug}/**/{marker}', recursive=True), key=len)
    assert hits, f'dataset {slug} not attached ({marker})'
    return os.path.dirname(hits[0])
models = find_dir('casmi26-models13t', 'vocab.json')
code_src = os.path.join(models, 'code')
code = '/kaggle/working/code'
shutil.copytree(code_src, code, dirs_exist_ok=True)   # writable copy (numba cache)
pr = find_dir('casmi26-v13td', 'parent_rerank.py')
for f_ in glob.glob(pr + '/*.py'):
    shutil.copy(f_, code)
os.environ['CASMI_PARENT_RERANK_MODEL'] = pr + '/lgb.txt'
os.environ['CASMI_STAGEB_BLEND'] = ','.join(pr + '/blend/' + x for x in ('c63m', 'r800l', 'sig2'))
os.environ['CASMI_PARENT_RERANK_DEADLINE_H'] = '4.0'   # rider (b), RESULTS 2026-11-02 00:24:14: 3.0 -> 4.0 h with the generation deadlines +1 h
os.environ['CASMI_GEN_DEADLINE_H'] = '5.5'
os.environ['CASMI_GEN2_DEADLINE_H'] = '6.25'
os.environ['CASMI_CODE'] = code
os.environ['CASMI_MODELS'] = models
os.environ['CASMI_LIB'] = find_dir('casmi26-lib10', 'lib_frag.npz')
os.environ['CASMI_STRUCTDB'] = find_dir('casmi26-structdb', 'smiles.bin')
os.environ['CASMI_WORKERS'] = '4'
os.environ['TORCH_DISABLE_NATIVE_JIT'] = '1'
os.environ['CASMI_GEN_PENALTY_SRC'] = '{"0":0.5,"1":0.75,"2":0.5,"3":0.5}'   # AN .75 (was 1.25 in v13tabr)
os.environ['CASMI_FPS'] = '1'   # PR-2 FPS step in write_submission (casmi26-v13td kaggle_infer.fps_apply), after the priors, before finalize()
# memory / GPU sampler (work/tools/add_mem_sampler.py): separate process, 30 s, /kaggle/working/mem.log =
# epoch memory.current anon file memory.max gpu_MiB
subprocess.Popen(['bash', '-c', 'while true; do m=$(cat /sys/fs/cgroup/memory.current 2>/dev/null || cat /sys/fs/cgroup/memory/memory.usage_in_bytes 2>/dev/null || echo -1); an=$(awk \'$1=="anon"{print $2}\' /sys/fs/cgroup/memory.stat 2>/dev/null); [ -n "$an" ] || an=$(awk \'$1=="total_rss"{print $2}\' /sys/fs/cgroup/memory/memory.stat 2>/dev/null); fi=$(awk \'$1=="file"{print $2}\' /sys/fs/cgroup/memory.stat 2>/dev/null); [ -n "$fi" ] || fi=$(awk \'$1=="total_cache"{print $2}\' /sys/fs/cgroup/memory/memory.stat 2>/dev/null); mx=$(cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null || echo -1); g=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr "\\n" ","); echo "$(date +%s) $m ${an:--1} ${fi:--1} $mx $g" >> /kaggle/working/mem.log; sleep 30; done'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
sys.path.insert(0, code)
import kaggle_infer
kaggle_infer.main()
