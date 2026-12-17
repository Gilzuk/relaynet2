"""Exploratory joint run/block intervals, reference operating points and E1."""
from archive import np,pd
from compare_bounds import cube
import sys

def weights(g,n):
    return g.multinomial(n,np.ones(n)/n,size=500)/n
def e1():
    t=pd.read_csv('../review_checks_2_part_e.csv')
    def values(m,col):
        return t[t.method==m].pivot(index='seed',columns='block',values=col).values/19790
    for col in ['relay_errors','errors']:
        a=values('LS DFE',col);b=values('PC-MLP + feedback',col)
        assert a.shape==b.shape==(20,1000)
        g=np.random.default_rng(89251)
        y=np.concatenate([((weights(g,20)@(b-a))*weights(g,1000)).sum(1) for _ in range(20)])
        print('E1',col,a.mean(),b.mean(),1-b.mean()/a.mean(),b.mean()-a.mean(),np.quantile(y,[.025,.975]))

def snr():
    g=np.random.default_rng(89252)
    out=[]
    for target,pts in [(.10,[6,7,8]),(.05,[8,9,10]),(.01,[12,14,16])]:
        t=np.stack([cube(n)[:,:,[1,3]]/19790 for n in pts])
        t=t.transpose(0,3,1,2)
        def threshold(m):
            assert (np.diff(m,axis=1)<0).all() and (m[:,0]>target).all() and (m[:,-1]<target).all()
            k=(m[:,1]>target).astype(int)
            lo=np.take_along_axis(m,k[:,None,:],axis=1)[:,0]
            hi=np.take_along_axis(m,k[:,None,:]+1,axis=1)[:,0]
            return np.take(pts,k)+(pts[1]-pts[0])*np.log(lo/target)/np.log(lo/hi)
        a,b=threshold(t.mean((2,3))[None])[0]
        reps=[]
        for _ in range(20):
            w=weights(g,200)
            z=weights(g,t.shape[-1])
            m=np.stack([np.stack([((w@u)*z).sum(1) for u in v],axis=1) for v in t],axis=1)
            h=threshold(m)
            reps.extend(h[:,0]-h[:,1])
        out.append([target,a,b,a-b,*np.quantile(reps,[.025,.975])])
    pd.DataFrame(out,columns='target ls_db learned_db saving_db low high'.split()).to_csv('snr_savings.csv',index=False)
    print(out)

def hold():
    t=pd.read_csv('../transfer/heldout_counts.csv.gz')
    assert len(t)==36000 and not t.duplicated(['profile','Hz','block','run']).any()
    out=[]
    g=np.random.default_rng(89253)
    W=np.vstack([weights(g,20) for _ in range(20)])
    B=np.vstack([weights(g,200) for _ in range(20)])
    for (p,f),r in t.groupby(['profile','Hz'],sort=False):
        def m(key):return r.pivot(index='run',columns='block',values=key).values/19790
        a,b,c,d=map(m,['diff_d','raw_d','ls_d','pc_d'])
        assert a.shape==(20,200) and (a==a[:1]).all() and (b==b[:1]).all()
        row=[p,f,a.mean(),b.mean(),c.mean(),d.mean()]
        for z in (a,b,c):
            row.extend([np.mean(d-z),*np.quantile(((W@(d-z))*B).sum(1),[.025,.975])])
        out.append(row)
    q=pd.DataFrame(out,columns='profile hz diff slice ls learned vs_diff dl dh vs_slice sl sh vs_ls ll lh'.split())
    print(q.round(5).to_string(index=False))
    q.to_csv('../transfer/heldout_summary.csv',index=False)
if __name__=='__main__':
    if 'hold' in sys.argv:hold()
    else:e1();snr()

def asymmetric():
    rows=[]
    for first_snr in [0,5,10,20]:
        rates=cube(first_snr).mean((0,1))[[0,2]]/19790
        for second_snr in [0,5,10,20]:
            p=.5*(1-1/np.sqrt(1+10**(-second_snr/10)))
            a,b=p+(1-2*p)*rates
            rows.append([first_snr,second_snr,*rates,p,a,b,100*(a-b)/a])
    pd.DataFrame(rows,columns='hop1_db hop2_db ls_relay learned_relay floor expected_ls expected_learned gain_pct'.split()).to_csv('hop_sensitivity.csv',index=False)
