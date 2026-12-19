"""Inner-LOTO networks for alternative soft-sensor backbones (BiLSTM, Transformer) of the wear-increment evidence,
needed to identify their error models and calibrate the framework with them (JIM strengthening, 2026-12-19).
Outer networks of these backbones already exist in out/nets_{ds}_arch.pkl (3 seeds per tool, architecture study).
usage: NT=3 python jim_backbone/train_arch_inner.py PHM|NUAA"""
import sys, os, pickle, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lib import *
ds = sys.argv[1]; T = tags(ds)
OUT = f'out/nets_{ds}_archinner.pkl'
R = pickle.load(open(OUT, 'rb')) if os.path.exists(OUT) else {}
NIS = int(os.environ.get('NIS', '2'))
t0 = time.time()
for trunk in ['tf', 'lstm']:
    for k in T:
        tr = [t for t in T if t != k]
        for j in tr:
            tr2 = [t for t in tr if t != j]
            for s in range(NIS):
                key = ('inc', trunk, k, j, s)
                if key in R: continue
                net = train(tr2, target=inc_target, seed=s, arch=dict(trunk=trunk))
                R[key] = predict(net, j)
                pickle.dump(R, open(OUT + '.tmp', 'wb')); os.replace(OUT + '.tmp', OUT)
                print(key, round(time.time() - t0), flush=True)
print('DONE', flush=True)
