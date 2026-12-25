"""Score the frozen selectors once on the independent test blocks.  python final_eval.py  (or: SET SNR FIT for a dry run)"""
from common import *
from train_selector import data,choose,KINDS
import csv
Q=len(FAMILIES)
def policies(name,snr,fit):
    F,E,A=data(name,snr,fit); r=np.arange(len(E)); out={}; ch={}
    for k in KINDS:
        ck=np.load(ROOT/'checkpoints'/f'selector_{k}_snr{snr}_fit{fit}.npz'); ch[k]=choose(ck,F,A); out['selector_'+k]=E[r,ch[k]]
    out['best_fixed']=E[:,int(ck['best_fixed'])]; out['best_fixed_per_family']=E[r,ck['best_fixed_per_family'][A]]; out['oracle']=E.min(1)
    z=np.load(ROOT/'counts'/f'{name}_snr{snr}_fit{fit}.npz')
    if int(z['replicates']): out['channel_oracle']=E[r,z['replicate_dest_errors'].argmin(1)]
    for j,c in enumerate(COMBOS): out[c]=E[:,j]
    return out,ch,A,COMBOS[int(ck['best_fixed'])]
def boot(M,A):
    """Resample blocks with replacement within each family; all policies share the resampled blocks."""
    g=np.random.default_rng(TAG['bootstrap']); R=CFG['bootstrap_replicates']; tot=np.zeros((R,M.shape[1])); m=0
    for i in range(Q):
        B=M[A==i]; m+=len(B); tot+=np.concatenate([g.multinomial(len(B),np.full(len(B),1/len(B)),R//20).astype('f')@B.astype('f') for _ in range(20)])
    return tot/m/N
ci=lambda v:np.quantile(v,[.025,.975])
def analyse(name,snr,fit):
    out,ch,A,fx=policies(name,snr,fit); names=list(out); M=np.stack([out[k] for k in names],1); W=boot(M,A); b=M.mean(0)/N; ix={k:i for i,k in enumerate(names)}
    primary=snr==CFG['snr_db_primary'] and fit==0
    ber=[dict(snr=snr,fit=fit,policy=k,fixed_choice=fx if k=='best_fixed' else '',ber=b[i],lo=ci(W[:,i])[0],hi=ci(W[:,i])[1],bit_errors=int(M[:,i].sum()),scored_bits=N*len(M)) for i,k in enumerate(names)]
    con=[]; pairs=[('selector_'+k,r) for k in KINDS for r in ('best_fixed','best_fixed_per_family','oracle')]+[('oracle','best_fixed')]+([('channel_oracle','best_fixed')] if 'channel_oracle' in ix else [])
    for p,r in pairs:
        d=W[:,ix[p]]-W[:,ix[r]]; q=d/W[:,ix[r]]; diff=b[ix[p]]-b[ix[r]]; dl,dh=ci(d); ql,qh=ci(q)
        con.append(dict(snr=snr,fit=fit,policy=p,reference=r,ber_policy=b[ix[p]],ber_reference=b[ix[r]],absolute=diff,abs_lo=dl,abs_hi=dh,relative=diff/b[ix[r]],rel_lo=ql,rel_hi=qh,
            blocks_better=int((out[p]<out[r]).sum()),blocks_worse=int((out[p]>out[r]).sum()),blocks=len(M),status='validated (prespecified primary)' if primary and (p,r)==('selector_joint','best_fixed') else 'validated (prespecified key secondary)' if primary and (p,r) in (('selector_joint','oracle'),('oracle','best_fixed')) else 'exploratory'))
    perf=[]
    for i,(L,T) in enumerate(FAMILIES):
        k=A==i; e=dict(snr=snr,fit=fit,L=L,T=T,blocks=int(k.sum()),**{c:out[c][k].mean()/N for c in COMBOS},selector_joint=out['selector_joint'][k].mean()/N,oracle=out['oracle'][k].mean()/N,
            channel_oracle=out['channel_oracle'][k].mean()/N if 'channel_oracle' in out else '',**{f'share_{c}':float(np.mean(ch['joint'][k]==j)) for j,c in enumerate(COMBOS)})
        perf.append(e)
    np.savez_compressed(ROOT/'counts'/f'choices_{name}_snr{snr}_fit{fit}.npz',**{k:v.astype('uint8') for k,v in ch.items()},combos=COMBOS)
    return ber,con,perf
if __name__=='__main__':
    t0=time.time(); a=sys.argv[1:]
    runs=[(a[0],int(a[1]),int(a[2]))] if a else [('test',s,0) for s in [CFG['snr_db_primary'],*CFG['snr_db_secondary']]]+[('test',CFG['snr_db_primary'],f) for f in CFG['fits_secondary']]
    from multiprocessing import Pool
    with Pool(CFG['workers']) as pool: res=pool.starmap(analyse,runs,chunksize=1)
    pre='dry_' if a else ''; files=[]
    for j,nm in enumerate(['ber_summary','contrasts','per_family']):
        rows=[r for x in res for r in x[j]]; p=ROOT/'results'/f'{pre}{nm}.csv'; files.append(p)
        with open(p,'w',newline='') as f: w=csv.DictWriter(f,rows[0]); w.writeheader(); w.writerows(rows)
    manifest('final',pre+'summary',files+[ROOT/'counts'/f'choices_{r[0]}_snr{r[1]}_fit{r[2]}.npz' for r in runs],{'bootstrap':TAG['bootstrap'],'resamples':CFG['bootstrap_replicates']},t0)
    for x in res:
        for c in x[1]: print(c['snr'],c['fit'],c['policy'],'-',c['reference'],'%.6f vs %.6f'%(c['ber_policy'],c['ber_reference']),'abs %.2e [%.2e, %.2e]'%(c['absolute'],c['abs_lo'],c['abs_hi']),'rel %+.2f%% [%+.2f, %+.2f]'%tuple(100*c[k] for k in('relative','rel_lo','rel_hi')),c['blocks_better'],c['blocks_worse'],flush=True)
