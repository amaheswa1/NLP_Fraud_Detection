from src.pipeline import normalize, split_three, choose_threshold, metrics, adversarial_transform
import numpy as np
assert normalize('<p>Hello &amp; world</p>')=='Hello & world'
y=np.array([0,0,1,1]*30);g=np.repeat(np.arange(40),3)
a,b,c=split_three(y,g,42)
assert not (set(g[a])&set(g[b]) or set(g[b])&set(g[c]) or set(g[a])&set(g[c]))
assert 0<choose_threshold(np.array([0,1]),np.array([.1,.9]))<1
assert metrics(np.array([0,1]),np.array([0.,1.]),.5)['fraud_f1']==1
print('basic tests passed')
