# CASMI26 submission notebook (v13tabrfs): v13tabrf unchanged except overlay casmi26-v13te (= casmi26-v13td + prefetchd.py, the S1 structdb prefetch daemon, and its hook lines in kaggle_infer.py), CASMI_STRUCTDB_PREFETCH=1 (work/rt_1106/plan/memo.md section 2.1, md5 e6497622; output-neutral by construction, gated by KT-S1a-d) and the M-G meter columns of the mem.log sampler (memo section 2.3; log only)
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
pr = find_dir('casmi26-v13tg', 'parent_rerank.py')
for f_ in glob.glob(pr + '/*.py'):
    shutil.copy(f_, code)
os.environ['CASMI_PARENT_RERANK_MODEL'] = pr + '/lgb.txt'
os.environ['CASMI_STAGEB_BLEND'] = ','.join(pr + '/blend/' + x for x in ('c63m', 'r800l', 'sig2'))
os.environ['CASMI_PARENT_RERANK_DEADLINE_H'] = '4.0'   # rider (b), RESULTS 2026-11-02 00:24:14: 3.0 -> 4.0 h with the generation deadlines +1 h
os.environ['CASMI_GEN_DEADLINE_H'] = '5.5'
os.environ['CASMI_GEN2_DEADLINE_H'] = '6.25'
os.environ['CASMI_PR_GL_DEADLINE_H'] = '4.5'   # s1fold F2 (work/kr_1106/verify/memo.md R1): the parent re-rank GLACIER call ends by 4.5 h elapsed (PR 4.0 + 0.5 h); its molecules then keep the deployed parents
os.environ['CASMI_PARENT_ONTOP'] = '1'   # L5p (work/l5p/STAMP_L5P.md md5 05af2dad, sections 2.1-2.6; docs/RESULTS.md 'L5p STAMPED'): parent_rerank.py of casmi26-v13tg pools the deployed TOPK 300 first, then the COCONUT-stratum rows of L5's COC TOPK it lacks; its rerank sorts by -s
os.environ['CASMI_CODE'] = code
os.environ['CASMI_MODELS'] = models
os.environ['CASMI_LIB'] = find_dir('casmi26-lib10', 'lib_frag.npz')
os.environ['CASMI_STRUCTDB'] = find_dir('casmi26-structdb', 'smiles.bin')
os.environ['CASMI_WORKERS'] = '4'
os.environ['TORCH_DISABLE_NATIVE_JIT'] = '1'
os.environ['CASMI_GEN_PENALTY_SRC'] = '{"0":0.5,"1":0.75,"2":0.5,"3":0.5}'   # AN .75 (was 1.25 in v13tabr)
os.environ['CASMI_FPS'] = '1'   # PR-2 FPS step in write_submission (casmi26-v13td kaggle_infer.fps_apply), after the priors, before finalize()
os.environ['CASMI_STRUCTDB_PREFETCH'] = '1'   # S1: kaggle_infer starts code/prefetchd.py (separate read-only process; /kaggle/working/prefetch.log, prefetch_M.npy)
os.environ['CASMI_SMOKE'] = '0'   # KT-S1c (work/rt_1106/plan/memo.md 2.2): full-length visible commit = the S1 runtime gate; the hidden rerun processes every molecule either way
# memory / GPU sampler (work/tools/add_mem_sampler.py) + the M-G meter (work/rt_1106/plan/memo.md section 2.3; s1_1106 fix):
# separate process, 30 s, /kaggle/working/mem.log = epoch memory.current anon file memory.max gpu_MiB gpu_util_pct cpu_usage_usec
# (per-GPU values comma-joined; cpu_usage_usec = cgroup v2 cpu.stat usage_usec, else v1 cpuacct.usage / 1000; unavailable = -1)
subprocess.Popen(['bash', '-c', 'while true; do m=$(cat /sys/fs/cgroup/memory.current 2>/dev/null || cat /sys/fs/cgroup/memory/memory.usage_in_bytes 2>/dev/null || echo -1); an=$(awk \'$1=="anon"{print $2}\' /sys/fs/cgroup/memory.stat 2>/dev/null); [ -n "$an" ] || an=$(awk \'$1=="total_rss"{print $2}\' /sys/fs/cgroup/memory/memory.stat 2>/dev/null); fi=$(awk \'$1=="file"{print $2}\' /sys/fs/cgroup/memory.stat 2>/dev/null); [ -n "$fi" ] || fi=$(awk \'$1=="total_cache"{print $2}\' /sys/fs/cgroup/memory/memory.stat 2>/dev/null); mx=$(cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null || echo -1); g=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr "\\n" ","); u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | tr "\\n" ","); cu=$(awk \'$1=="usage_usec"{print $2}\' /sys/fs/cgroup/cpu.stat 2>/dev/null); [ -n "$cu" ] || cu=$(awk \'{printf "%.0f", $1 / 1000}\' /sys/fs/cgroup/cpuacct/cpuacct.usage 2>/dev/null); echo "$(date +%s) $m ${an:--1} ${fi:--1} $mx ${g:--1} ${u:--1} ${cu:--1}" >> /kaggle/working/mem.log; sleep 30; done'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
sys.path.insert(0, code)
import kaggle_infer
kaggle_infer.main()
