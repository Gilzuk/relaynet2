"""Verify coded reference decoding and replay two independent paired blocks."""
import coded as c
import numpy as np
from itertools import product
c.w=c.fit()
assert len(c.w)==15
g=np.random.default_rng(733)
z=g.uniform(-1,1,(64,404))
# Force the remaining input bits to zero via high-confidence tail outputs.
# Starting at step 10, both outputs +1 imply a zero middle input.
z[:,20:]=100
z[:,18:20]=0
# Enumerate every prefix consistent with the forced suffix.
v=np.ones((1024,200))
v[:,:10]=list(product([-1.,1.],repeat=10))
best=np.max(z@c.enc(v).T,axis=1)
np.testing.assert_allclose(np.sum(c.enc(c.viterbi(z))*z,axis=1),best)
for case,b,n in [('slow',3,14),('ETU',97,16)]:
 a=np.load('codedgrid_'+case+'.npz')
 np.testing.assert_allclose(c.w,a['weights'])
 np.testing.assert_array_equal(c.coded_trial((case,b,n)),a['counts'][n-8,b])
print('Passed exhaustive prefix metric and paired replays')
