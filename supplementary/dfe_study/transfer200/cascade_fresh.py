"""20 dB secondary check. Independent paired test blocks nested in each training run."""
import cascade as c
from cascade import np,ct,s,subprocess
def setup():
    global fun,wt
    c.init()
    wt=np.ascontiguousarray(c.w.transpose(0,2,1).reshape(200,181))
    fun=ct.CDLL('./single.so').score
    fun.restype=None
    fun.argtypes=[ct.c_int]+[np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')]*4
def block(arg):
    i,b=arg
    x,z,h,nr,ni=c.observations(20,b)
    def detect(z):
        a=np.ones(len(z)+5);d=a.copy()
        features=np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(np.pad(z,(5,10)),11))
        fun(len(a),features,wt[i],a,d)
        return a[5:-5],d[5:-5]
    rows=[]
    for k,a in enumerate(detect(z)):
        u=np.convolve(a,h[:3])[:len(a)]
        y=u/np.sqrt(1+(u/1.2)**2)*(h[3]+1j*h[4])+nr+1j*ni
        v=np.ascontiguousarray((y*np.exp(-.5j*np.angle(np.sum(y[:20]**2)))).real)
        d=detect(v)[k]
        r=a[200:-5]*a[199:-6];q=d[195:-5]*d[194:-6]
        e=r!=x[205:-5];f=q!=r
        rows.append([np.count_nonzero(t) for t in (e,f,e&f,e^f)])
    return rows
if __name__=='__main__':
    subprocess.run(['g++','-O3','-march=native','-ffast-math','-shared','-fPIC','score.cpp','-o','single.so'],check=True)
    with s.Pool(9,initializer=setup) as p:
        ref=np.load('cascade_20.npz')['counts']
        check=[(i,i) for i in range(200)]
        np.testing.assert_array_equal(p.map(block,check),ref[np.arange(200),np.arange(200),:,:4])
        jobs=[(i,100000+200*i+b) for i in range(200) for b in range(200)]
        a=np.array(p.map(block,jobs,chunksize=20),dtype=np.uint16).reshape(200,200,2,4)
    np.savez_compressed('cascade_fresh.npz',counts=a,block_ids=np.arange(100000,140000).reshape(200,200),seeds=np.arange(4101,4301),snr=20,metrics=['hop1','hop2','joint','destination'],receivers=['LS','Learned'],bits=19790)
    t=a[:,:,:,3].astype(float)
    v=t[:,:,1]-t[:,:,0]
    run=v.mean(1)/19790
    ci=np.quantile(np.random.default_rng(3293).choice(run,(10000,200)).mean(1),[.025,.975])
    print(t.mean((0,1))/19790,v.mean()/19790,ci,(v!=0).sum(),(run<0).sum(),(run==0).sum(),flush=True)
