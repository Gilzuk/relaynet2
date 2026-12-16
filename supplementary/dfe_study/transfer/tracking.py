"""Paired frozen transfer test. Run in this directory."""
import study as st
import mobility as mo
import numpy as np
import csv,gzip,subprocess
from multiprocessing import Pool

def track(y):
    sums=np.cumsum(y*y)
    sums[128:]-=sums[:-128].copy()
    # Carry the last nonzero sum's angle across any exact zero.
    if np.any(sums==0):
        ix=np.maximum.accumulate(np.where(sums!=0,np.arange(len(y)),0))
        sums=sums[ix]
    return .5*np.unwrap(np.angle(sums))

def run(b):
    rows=[]
    for name,f,x,y,w2,_ in mo.draws(1000000+b):
        diff=mo.count(np.sign((y[mo.sl]*y[204:-6].conj()).real),x,w2)
        fixed=st.features(y,.5*np.angle(y[:20]@y[:20]))
        moving=st.features(y,track(y))
        for i,w in enumerate(st.weights):
            row=[name,f,b,4101+i,*diff]
            for c in (fixed,moving):
                ls=np.ones(mo.n); net=np.ones(mo.n)
                st.score(mo.n,c,w,ls,net)
                for u in (ls,net):
                    row.extend(mo.count(u[mo.sl]*u[204:-6],x,w2))
            rows.append(row)
    return rows

if __name__=='__main__':
    subprocess.run(['g++','-O3','-shared','-fPIC','score.cpp','-o','score.so'],check=True)
    with gzip.open('tracking_counts.csv.gz','wt') as out,Pool(7,initializer=st.setup) as pool:
        wr=csv.writer(out)
        wr.writerow('profile Hz block seed diff_r diff_d ls_r ls_d pc_r pc_d tls_r tls_d tpc_r tpc_d'.split())
        for i,rows in enumerate(pool.imap(run,range(200))):
            wr.writerows(rows)
            if i%20==0: print(i,flush=True)
