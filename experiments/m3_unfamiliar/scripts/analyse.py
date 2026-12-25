"""Pooled BER, paired contrasts and the stop rule.  python analyse.py [dev|test]"""
from m3 import *
import csv, multiprocessing as mp
name=sys.argv[1] if len(sys.argv)>1 else 'test'; R=C3['bootstrap_replicates']; UNF=['covered','stronger','otherlaw']; FEW=[10,25]; TRAINABLE=('neural','N_broad','W_broad','lmmse','rapp','mixture'); out=[]; con=[]; verdict={}
def ratio(E,p,r,seed,a):
    """geometric mean over conditions of the BER ratio p/r, minus 1; E: one (block x receiver) array per cell and pilot length; blocks resampled within conditions"""
    g=np.random.default_rng([TAG3['bootstrap'],seed]); x=np.exp(np.mean([np.log(e[:,[p,r]].mean(0)) for e in E],0)); w=0
    for e in E: B=len(e); w=w+np.log(np.maximum(g.multinomial(B,np.full(B,1/B),R)@e[:,[p,r]]/B,1e-12))/len(E)
    q=np.exp(w[:,0]-w[:,1])-1; return x[0]/x[1]-1,*np.quantile(q,[a/2,1-a/2]),x[0],x[1]
def job(j): cs,ps,w,b,p,r,seed,a=j; return ratio(E(cs,ps,w,b),ix(p),ix(r),seed,a)   # e, E, ix: globals of the current SNR, inherited by fork
for snr in (10,15):
    f=ROOT3/'counts'/f'{name}_snr{snr}.npz'
    if not f.exists(): continue
    z=np.load(f); e=z['errors'].astype(float); RX=list(z['receivers']); ix=RX.index; nw=int((z['errors'][0,0,:,0,ix('W_broad'),0]<65535).sum()); prep=json.loads((ROOT3/'results'/f'preparation_snr{snr}.json').read_text())
    for i,c in enumerate(CELLS):
        for j,P in enumerate(PILOTS):
            for k,r in enumerate(RX):
                b=nw if r=='W_broad' else e.shape[2]
                for w,nm in ((0,'frame'),(1,'first200')): out.append(dict(snr=snr,cell=c,pilots=P,receiver=r,window=nm,relay_ber=e[i,j,:b,0,k,w].mean()/[N,NS][w],destination_ber=e[i,j,:b,1,k,w].mean()/[N,NS][w],blocks=b))
    def E(cells,ps,w,b=None): return [e[list(CELLS).index(c),PILOTS.index(P),:b,1,:,w]/[N,NS][w] for c in cells for P in ps]
    # the classical reference is fixed per SNR by the validation BER pooled over the few-pilot settings, not by the test
    val={k:np.exp(np.mean([np.log(prep[str(P)]['settings'][k]['validation_ber']) for P in FEW])) for k in ('lmmse','rapp')}; ref=min(val,key=val.get); seed=0; jobs=[]
    groups=[('unfamiliar, 10 and 25 pilots',UNF,FEW)]+[(f'{c}, {P} pilots',[c],[P]) for c in CELLS for P in PILOTS]
    for w,nm in ((0,'frame'),(1,'first200')):
        for lab,cs,ps in groups:
            for p,r in ((ref,'genie'),('neural',ref),('neural','mixture'),('mixture',ref),('lmmse','rapp'),('N_broad',ref),('W_broad',ref),('T_broad',ref),('T_narrow',ref),('N_broad','T_broad'),('N_narrow','T_narrow')):
                if p==r: continue
                seed+=1; prim=snr==10 and w==0 and lab.startswith('unf') and (p,r) in ((ref,'genie'),('neural',ref)); a=.025 if prim else .05
                jobs.append((cs,ps,w,nw if 'W_broad' in (p,r) else None,p,r,seed,a)); con.append(dict(snr=snr,window=nm,group=lab,policy=p,reference=r,level=1-a,status='prespecified' if prim else 'exploratory'))
    # added after the test: the network against the linear estimate, which is the better classical one at 15 dB. Last, so no other seed moves.
    for w,nm in ((0,'frame'),(1,'first200')):
        for lab,cs,ps in groups: seed+=1; jobs.append((cs,ps,w,None,'neural','lmmse',seed,.05)); con.append(dict(snr=snr,window=nm,group=lab,policy='neural',reference='lmmse',level=.95,status='added after the test'))
    with mp.get_context('fork').Pool(C3['workers']) as pool: Q=pool.map(job,jobs,chunksize=4)
    for c,q in zip(con[-len(jobs):],Q):
        c.update(relative=q[0],lo=q[1],hi=q[2],policy_ber=q[3],reference_ber=q[4])
        if c['status']=='prespecified': verdict['headroom' if c['reference']=='genie' else 'neural_vs_classical']=dict(policy=c['policy'],reference=c['reference'],relative=q[0],interval=[q[1],q[2]])
for f,rows in (('summary',out),('contrasts',con)):
    with open(ROOT3/'results'/(f'{f}.csv' if name=='test' else f'dev_{f}.csv'),'w',newline='') as h: w=csv.DictWriter(h,rows[0]); w.writeheader(); w.writerows(rows)
h,v=verdict['headroom'],verdict['neural_vs_classical']
verdict['step1_headroom_at_least_10_percent']=bool(h['relative']>=.10 and h['interval'][0]>0); verdict['step2_neural_gain_at_least_5_percent']=bool(v['relative']<=-.05 and v['interval'][1]<0)
verdict['decision']='continue' if verdict['step1_headroom_at_least_10_percent'] and verdict['step2_neural_gain_at_least_5_percent'] else 'stop'
(ROOT3/'results'/('verdict.json' if name=='test' else 'dev_verdict.json')).write_text(json.dumps(verdict,indent=1)+'\n'); print(json.dumps(verdict,indent=1))
for r in con:
    if r['group'].startswith('unf'): print(r['snr'],r['window'],f"{r['policy']} vs {r['reference']}: {100*r['relative']:+.1f}% [{100*r['lo']:+.1f}, {100*r['hi']:+.1f}]  {r['policy_ber']:.5f} {r['reference_ber']:.5f}")
