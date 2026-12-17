"""Validate both hops independently, analyze paired errors and render the comparison."""
from cascade import observations,np,s
from archive import read,pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
def decode(z,i,net):
    # Evaluate all four feedback histories separately, then follow the decisions.
    a=np.lib.stride_tricks.sliding_window_view(np.pad(z,5),11)
    states=np.array([[-1,-1],[-1,1],[1,-1],[1,1]])
    u=weights['U'][i].astype(float) if net else weights['ls'][i,:,None]
    scores=(a@u[:11])[:,None,:]+(states@u[11:])[None,:,:]
    t=np.tanh(scores)@weights['V'][i,:,0] if net else scores[:,:,0]
    out=np.ones(len(z));state=3
    for k in range(5,len(z)):
        bit=int(t[k,state]>=0);out[k]=2*bit-1;state=bit*2+state//2
    return out

def verify(n,b,i,net):
    x,z,h,re,im=observations(n,b)
    a=decode(z,i,net)[5:]
    u=np.convolve(a,h[:3])[:len(a)]
    y=u/np.sqrt(1+(u/1.2)**2)*(h[3]+1j*h[4])+re+1j*im
    v=(y*np.exp(-.5j*np.angle(y[:20]@y[:20]))).real
    d=decode(v,i,net)
    def info(t):return t[200:-5]*t[199:-6]
    r=info(a);q=info(d);src=x[205:-5]
    p1=r!=src;p2=q!=r
    return [np.count_nonzero(e) for e in [p1,p2,p1&p2,q!=src,info(np.sign(v))!=src]]
with np.load('fits.npz') as f:weights={k:f[k] for k in ('U','V','ls')}
g=np.random.default_rng(43199999)
W=g.multinomial(200,np.ones(200)/200,size=10000)/200
B=g.multinomial(200,np.ones(200)/200,size=10000)/200
def interval(v):return np.quantile(((W@v)*B).sum(1),[.025,.975])
out=[]
for n in (0,5,10,20):
    t=np.load(f'cascade_{n}.npz')['counts'].astype(np.int32)
    assert t.shape==(200,200,2,5) and np.all(t[:,:,:,3]==t[:,:,:,0]+t[:,:,:,1]-2*t[:,:,:,2])
    np.testing.assert_array_equal(t[:,:,:,0],read(n)[0][:,:,[0,2]])
    for i,b in [(0,0),(53,87),(199,199)]:
        for net in (0,1):np.testing.assert_array_equal(t[i,b,net],verify(n,b,i,net))
    p=t.mean(axis=(0,1))/19790
    diff=t[:,:,1,3]-t[:,:,0,3]
    row={'snr_db':n}
    for j,m in enumerate(['ls','learned']):
        for k,key in enumerate(['hop1','hop2','joint','dest','slicer_dest']):row[m+'_'+key]=p[j,k]
        row[m+'_independent_prediction']=p[j,0]+p[j,1]-2*p[j,0]*p[j,1]
    lo,hi=interval(diff/19790)
    row.update(delta=diff.mean()/19790,low=lo,high=hi,gain_pct=100*(1-p[1,3]/p[0,3]),wins=(diff.sum(1)<0).sum(),ties=(diff.sum(1)==0).sum(),different_blocks=np.any(diff,axis=0).sum())
    out.append(row)
d=pd.DataFrame(out)
d.to_csv('cascade_summary.csv',index=False)
print(d[['snr_db','ls_dest','learned_dest','delta','low','high','gain_pct','wins','ties','different_blocks']].to_string(index=False))
plt.rcParams.update({'font.size':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,(ax,bx)=plt.subplots(1,2,figsize=(7.14,2.76),layout='constrained')
for name,label,c,style in [('ls','LS-DFE','#bb4e12','o--'),('learned','Learned DFE','#155db1','s-')]:
    ax.semilogy(d.snr_db,d[name+'_dest'],style,ms=4.2,color=c,label=label,mfc='white' if name=='ls' else c)
ax.set(xlabel='Nominal SNR per hop (dB)',ylabel='Destination BER',xticks=[0,5,10,20])
ax.legend(frameon=False)
r=d.iloc[2]
for i,(name,c) in enumerate([('ls','#bb4e12'),('learned','#155db1')]):
    y=[r[name+'_'+k]*100 for k in ('hop1','hop2','dest')]
    bars=bx.bar(np.arange(3)+(i-.5)*.36,y,.34,color=c)
    bx.bar_label(bars,fmt='%.2f',fontsize=7,padding=2)
bx.set_xticks(range(3),['Relay','Hop 2 only','End-to-end'])
bx.set(ylabel='Bit error rate (%)',ylim=(0,3.3))
for a,title in [(ax,'(a)  Same DFE on both hops'),(bx,'(b)  Error rates at 10 dB per hop')]:
    a.set_title(title,fontsize=9,loc='left',weight='bold')
    a.set_axisbelow(True);a.grid(axis='y',alpha=.25)
fig.savefig('cascade.pdf',metadata={'CreationDate':None})
fig.savefig('cascade.png',dpi=250)
