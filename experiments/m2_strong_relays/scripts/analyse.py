"""Pooled BER, block failures and paired contrasts.  python analyse.py [dev|test]"""
from base import *
import csv
name=sys.argv[1] if len(sys.argv)>1 else 'test'; R=C2['bootstrap_replicates']; F=len(FAMILIES)
def load_counts(mode,snr):
    f=ROOT2/'counts'/f'{mode}_{name}_snr{snr}.npz'
    return np.load(f) if f.exists() else None
def boot(M):
    """M: family x block x column. Blocks are resampled within families; all columns share the resampled blocks."""
    g=np.random.default_rng(TAG2['bootstrap']); B=M.shape[1]
    return sum(g.multinomial(B,np.full(B,1/B),R).astype(float)@M[i].astype(float) for i in range(F))/(F*B)
ci=lambda v,a=.05:np.quantile(v,[a/2,1-a/2])
def contrast(rows,mode,snr,metric,W,b,names,p,r,primary=False):
    i,j=names.index(p),names.index(r); d=W[:,i]-W[:,j]
    with np.errstate(all='ignore'): q=d/W[:,j]
    a=.05/3 if primary else .05; lo,hi=ci(d,a); q=q[np.isfinite(q)]; ql,qh=np.quantile(q,[a/2,1-a/2]) if len(q)>=.99*R else (np.nan,np.nan)
    rows.append(dict(mode=mode,snr=snr,metric=metric,policy=p,reference=r,value=b[i],reference_value=b[j],absolute=b[i]-b[j],abs_lo=lo,abs_hi=hi,relative=(b[i]-b[j])/b[j] if b[j] else '',rel_lo=ql,rel_hi=qh,level=1-a,status='prespecified primary' if primary else 'exploratory'))
ber=[];con=[];per=[]
for snr in [10,5,15]:
    z=load_counts('uncoded',snr)
    if z is None: continue
    names=list(z['receivers'])
    for node in ('relay','dest'):
        M=z[node]/N; W=boot(M); b=M.mean((0,1))
        for i,k in enumerate(names): ber.append(dict(mode='uncoded',snr=snr,metric=node+'_ber',system=k,value=b[i],lo=ci(W[:,i])[0],hi=ci(W[:,i])[1],blocks=M.shape[0]*M.shape[1]))
        for p,r in (('V','N'),('W','N'),('T','N'),('W','T'),('V','L'),('N','L'),('W','V')): contrast(con,'uncoded',snr,node+'_ber',W,b,names,p,r,snr==10 and node=='dest' and (p,r) in (('V','N'),('W','N')))
        for i,f in enumerate(z['families']): per.append(dict(mode='uncoded',snr=snr,metric=node+'_ber',family=str(f),**{k:M[i,:,j].mean() for j,k in enumerate(names)}))
for snr in C2['snr_db_coded']['all']:
    z=load_counts('coded',snr)
    if z is None: continue
    names=list(z['systems']); pr=C2['snr_db_coded']['primary']
    for metric,M in (('info_ber',z['dest']/int(z['bits'])),('block_failures',(z['dest']>0)*1.)):
        W=boot(M); b=M.mean((0,1))
        for i,k in enumerate(names): ber.append(dict(mode='coded',snr=snr,metric=metric,system=k,value=b[i],lo=ci(W[:,i])[0],hi=ci(W[:,i])[1],blocks=M.shape[0]*M.shape[1]))
        for p,r in (('T_dec/T3','N_hard/T3'),('T3_dec/T3','N_hard/T3'),('T3_dec/T3','T_dec/T3'),('T_dec/T3','N_dec/T3'),('N_dec/T3','N_hard/T3'),('T_hard/T3','N_hard/T3'),('W_dec/T3','T_dec/T3'),('N_dec/N','L_dec/L'),('T3_dec/T3','L_dec/L'),('T3_dec/T3','perfect/T3')):
            if p in names: contrast(con,'coded',snr,metric,W,b,names,p,r,snr==pr and metric=='info_ber' and (p,r)==('T_dec/T3','N_hard/T3'))
        for i,f in enumerate(z['families']): per.append(dict(mode='coded',snr=snr,metric=metric,family=str(f),**{k:M[i,:,j].mean() for j,k in enumerate(names)}))
pre='' if name=='test' else name+'_'
for f,rows in (('summary',ber),('contrasts',con),('per_family',per)):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with open(ROOT2/'results'/f'{pre}{f}.csv','w',newline='') as h: w=csv.DictWriter(h,keys,restval=''); w.writeheader(); w.writerows(rows)
for r in ber: print(r['mode'],r['snr'],r['metric'],r['system'].ljust(11),'%.6f [%.6f, %.6f]'%(r['value'],r['lo'],r['hi']))
for r in con:
    if r['status']!='exploratory': print('PRIMARY',r['mode'],r['snr'],r['metric'],r['policy'],'-',r['reference'],'%.3e [%.3e, %.3e]'%(r['absolute'],r['abs_lo'],r['abs_hi']),'relative %+.1f%% [%+.1f, %+.1f]'%tuple(100*r[k] for k in('relative','rel_lo','rel_hi')),'level %.4f'%r['level'])
