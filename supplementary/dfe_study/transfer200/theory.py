"""Reference family. Genie reveals all encoded symbols except s_k and the true channel."""
from itertools import product
import numpy as np
from scipy.special import ndtr
def distance(order):
    z,w=np.polynomial.legendre.leggauss(order)
    h1,h2=np.meshgrid(.5+.2*z,.35+.15*z)
    h0=1/np.sqrt(1+h1**2+h2**2)
    h1,h2=h1*h0,h2*h0
    def rapp(t):return t/np.sqrt(1+(t/1.2)**2)
    dist=[]
    for a,b,c,d in product((-1.,1.),repeat=4):
        offsets=(h1*b+h2*a,h0*c+h2*b,h0*d+h1*c)
        dist.append(np.sqrt(sum((rapp(u+h)-rapp(u-h))**2 for u,h in zip(offsets,(h0,h1,h2)))))
    return np.ravel(dist),np.tile(np.outer(w,w).ravel()/64,16)

def bounds(db,order=32):
    g=10**(np.asarray(db,dtype=float)/10)
    p=.5*(1-np.sqrt(g/(1+g)))
    d,w=distance(order)
    assert abs(w.sum()-1)<1e-12
    q=np.array([np.dot(w,ndtr(-d*np.sqrt(t/2))) for t in g])
    return np.c_[p,q,p+(1-2*p)*q]
if __name__=='__main__':
    db=np.arange(21)
    t=bounds(db)
    print(np.c_[db,t][[0,5,10,12,14,16,18,20]])
    np.testing.assert_allclose(t,bounds(db,48),rtol=1e-9,atol=1e-16)
