"""Scale of the soft outputs of the linear and the neural DFE: one number per receiver, by logistic loss on the validation frames. Run after train.py.
python calibrate.py SNR [SNR ...]"""
from train import *
from multiprocessing import Pool
from scipy.optimize import minimize_scalar
def job(a):
    L,T,snr=a; m=load2(L,T,snr); Z,S,_=frames(L,T,snr,TAG2['val'],range(C2['validation_blocks'])); f=np.load(path(L,T,snr)); d={k:f[k] for k in f.files}
    for k in 'LN':
        q=np.concatenate([raw_llr(k,z,m)[P:P+N]*s[P:P+N] for z,s in zip(Z,S)]); r=minimize_scalar(lambda c:np.logaddexp(0,-c*q).mean(),bounds=(1e-3,100),method='bounded',options=dict(xatol=1e-5)); d['soft_'+k]=r.x; d['bits_'+k]=1-r.fun/np.log(2)
    np.savez(path(L,T,snr),**d); return fam(L,T),snr,*(round(float(d[k]),3) for k in ('soft_L','bits_L','soft_N','bits_N'))
if __name__=='__main__':
    with Pool(C2['workers']) as p:
        for r in p.imap(job,[(L,T,int(s)) for s in sys.argv[1:] for L,T in FAMILIES]): print(*r,flush=True)
