"""Create the stand-alone field and factory report from archived tables."""
import numpy as np,pandas as pd,matplotlib.pyplot as plt
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import simpleSplit, ImageReader
from reportlab.lib.colors import HexColor
from io import BytesIO
ink='#112D40';teal='#007969';blue='#2158AE';rust='#AC4B27';soft='#536E7A'
plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#93A4AE','axes.labelcolor':ink,'text.color':ink,'xtick.color':soft,'ytick.color':soft})
pdf=Canvas('RelayNet_Factory_Study.pdf',pagesize=(612,792))
pdf.setTitle('RelayNet | Industrial channel evidence')
def label(x,y,t,size=10,col=ink,b=False,right=False):
 pdf.setFont('Helvetica-Bold' if b else 'Helvetica',size);pdf.setFillColor(HexColor(col))
 (pdf.drawRightString if right else pdf.drawString)(x,792-y,t)
def para(y,t,size=10.5,width=520):
 for l in simpleSplit(t,'Helvetica',size,width):
  label(46,y,l,size);y+=size*1.38
 return y
def rule(y):
 pdf.setStrokeColor(HexColor('#A3C4CD'));pdf.line(46,792-y,566,792-y)
def start(i,title,deck):
 label(46,37,'RELAYNET    /    INDUSTRIAL CHANNELS',9,teal,True);label(566,37,'RESEARCH NOTE     %02d / 02'%i,9,soft,True,True);rule(48)
 label(46,82,title,21,ink,True);para(105,deck,11)
def chart(fig,y,h):
 b=BytesIO();fig.savefig(b,dpi=205,facecolor='white');b.seek(0);pdf.drawImage(ImageReader(b),46,792-y-h,width=520,height=h);plt.close(fig)
def table(y,rows,positions):
 for i,row in enumerate(rows):
  if not i or i%2==0:
   pdf.setFillColor(HexColor(ink if not i else '#EDF5F5'));pdf.rect(46,792-y-18,520,18,fill=1,stroke=0)
  for j,(x,v) in enumerate(zip(positions,row)):label(x,y+12,str(v),9,'#FFFFFF' if not i else ink,i==0,j>0)
  y+=18
 return y
def footer(link,name):
 rule(746);label(46,764,name,8,teal,True);pdf.linkURL(link,(45,18,467,41),relative=0)
 label(566,764,'18 DEC 2026',8,soft,True,True);pdf.showPage()
def pct(x):return '%.1f%%'%(100*x)
def rate(x):return ('%.3g'%x if x else '0 obs.')
d=pd.read_csv('width_factory_summary.csv');t=d[(d['sample']=='fresh')&(d.db==14)]
start(1,'Shorter memory in a simulated factory','The access link follows a reduced Indoor Factory model. The gateway link stays fixed within each block. Every receiver uses the same pilots, payload and noise for a given trial.')
label(46,154,'01    Fraction of blocks meeting BER 0.001 at 14 dB per hop',12,ink,True)
fig,axes=plt.subplots(1,2,figsize=(7.2,2.48),sharey=True)
for h,ax in zip([120,300],axes):
 for method,typ,c,m in [('DFE','long',soft,'o--'),('DFE','short',teal,'o-'),('learned','long',rust,'s--'),('learned','short',blue,'s-')]:
  a=t[(t.length==h)&(t.method==method)]
  ax.plot(range(3),100*a[typ+'_pass'],m,color=c,label=('DFE + soft' if method=='DFE' else 'NN2 + parity')+(' / 46' if typ=='short' else ' / 358'),lw=1.6,ms=4)
 ax.set(xticks=range(3),xticklabels=['5 Hz','20 Hz','70 Hz'],ylim=(0,105),yticks=np.arange(0,101,20),title=f'{h} x {h//2} x 10 m hall')
 ax.grid(axis='y',alpha=.2)
axes[0].set_ylabel('Blocks passing (%)')
fig.legend(*axes[0].get_legend_handles_labels(),ncol=4,frameon=False,loc='lower center',fontsize=7.5)
fig.subplots_adjust(bottom=.26,top=.84,left=.10,right=.98,wspace=.12)
chart(fig,165,180)
label(46,365,'02    Independent check on 200 fresh trials per condition',12,ink,True)
rows=[['Hall / Doppler','DFE 46 BER','NN 358 BER','NN 46 BER','NN 46 pass','NN 46 FER']]
for (h,f),g in t.groupby(['length','hz']):
 r=g.set_index('method');a=r.loc['learned']
 rows.append([f'{h} m / {f} Hz',rate(r.loc['DFE','short_BER']),rate(a.long_BER),rate(a.short_BER),pct(a.short_pass),pct(a.short_FER)])
table(378,rows,[53,215,306,391,476,557])
para(523,'DFE uses soft Viterbi decoding. NN2 uses 15 learned parity weights. BER counts information bits, FER counts frames with any error. Zero observed errors do not imply a zero population rate.',9.5)
label(46,570,'03    What was tested',12,ink,True)
para(591,'The original equalizer uses 129 complex samples and 100 past signs. The short version uses 17 complex samples and 12 signs. NN2 therefore falls from 718 to 94 equalizer weights. Lookahead falls from 112 to 12 symbols. The change was chosen after examining the first 200 trials. The check uses new channel, noise and payload seeds 200 through 399.',10)
para(661,'We use the 3GPP Indoor Factory delay-spread laws, 25 initial NLOS clusters and 20 rays per cluster, with a static LOS TDL-D backhaul. This SISO reduction omits spatial consistency, antenna patterns and path-loss modeling. It is not a full 3GPP system evaluation. Additional SNR points, paired differences and uncertainty are in width_factory_summary.csv.',10)
footer('https://www.etsi.org/deliver/etsi_tr/138900_138999/138901/17.00.00_60/tr_138901v170000p.pdf','Source   /   3GPP TR 38.901 V17.0.0, Tables 7.5-6 and 7.8-7')
a=np.load('ca02_track.npz');b=np.load('ca02_subset.npz');dt=np.diff(a['time'])*1000
start(2,'A measured robot route in Stuttgart','DICHASUS CA02 records a moving transmitter in the line-of-sight area of the ARENA2036 research factory. These tests use one measured link and one simulated link.')
label(46,153,'01    Coverage of the measured access link',12,ink,True)
fig,axes=plt.subplots(1,2,figsize=(7.2,2.5),layout='constrained')
x,y=a['pos'][:,:2].T
axes[0].plot(x,y,color='#B7CBD1',lw=.8);axes[0].scatter(*b['pos'][:,:2].T,s=7,c=teal)
axes[0].set(xlabel='X (m)',ylabel='Y (m)',title='Robot track and 200 selected records',aspect='equal')
g=pd.read_csv('ca02_trials.csv').query('normalization=="common" and db==14 and method=="DFE"').sort_values('trial')
axes[1].plot(b['time']-b['time'][0],10*np.log10(g.power),color=blue,lw=1)
axes[1].set(xlabel='Elapsed time (s)',ylabel='Relative power (dB)',title='Projected channel, antenna 0')
axes[1].grid(axis='y',alpha=.2)
chart(fig,163,177)
para(357,f"The full file contains {len(dt)+1:,} records over {np.ptp(a['time']):.1f} s. The median gap is {np.median(dt):.1f} ms. One slot lasts 2 ms. Each snapshot is therefore held constant for that slot. This experiment cannot test within-slot reacquisition.",10)
label(46,412,'02    Destination performance at 14 dB per hop',12,ink,True)
rows=[['Calibration / inputs','DFE + soft BER','NN2 + soft BER','NN2 + parity BER','Parity pass']]
for norm in ['unit','common']:
 for size,file in [(358,'ca02'),(46,'ca02_short')]:
  g=pd.read_csv(file+'_summary.csv');q=g[(g.normalization==norm)&(g.db==14)].set_index('method')
  rows.append([f'{norm.capitalize()} / {size}',*[rate(q.loc[m,'ber']) for m in ['DFE','NN2soft','learned']],pct(q.loc['learned','pass_rate'])])
table(426,rows,[53,247,350,470,557])
para(536,'Unit calibration normalizes each snapshot separately. Common calibration uses one RMS adjustment for all 200 snapshots and retains relative received power. Neither reconstructs absolute path loss. Each row covers 1.52 million simulated information bits on a single trajectory.',10)
label(46,600,'03    Limits of the evidence',12,ink,True)
para(622,'CSI was sorted by timestamp, converted to impulse responses, peak aligned and resampled. The receivers train anew on 4096 pilot symbols in each 20,000-symbol slot. Coding, amplifier saturation, bits, noise and gateway propagation are simulated. The route is neither a Detroit measurement nor a field test of a deployed relay. No claim of independent routes is made.',10)
para(700,'Data attribution under CC BY 4.0. F. Euchner and M. Gauger, Industrial Environment LoS Day 1, DaRUS V1, 2022. Subset and transformations described in FIELD.md.',9)
footer('https://doi.org/10.18419/DARUS-2507','Source   /   DICHASUS CA02, doi.org/10.18419/DARUS-2507')
start(3,'The low-Doppler advantage has limits','We hold the four-state soft Viterbi decoder fixed and change only the 46-input equalizer. The initial observation is checked on a new set of 200 paired channel and payload seeds.')
label(46,151,'01    Mean destination BER at 14 dB per hop',12,ink,True)
q=pd.read_csv('short_comparison.csv')
rows=[['Hall / Doppler','Linear DFE','NN2','Difference x 1,000','NN2 W / T / L']]
for r in q[q.db==14].itertuples():
 rows.append([f'{r.length} m / {r.hz} Hz',rate(r.DFE),rate(r.NN2soft),f'{r.delta*1000:+.3f}',f'{r.wins} / {r.ties} / {r.losses}'])
table(164,rows,[53,230,307,446,557])
para(309,'W / T / L counts blocks with fewer, equal or more errors using NN2. At 5 Hz the lower neural mean comes from very few differing blocks. At 20 Hz the paired intervals span zero. At 70 Hz the linear receiver gives a lower mean in both halls. The halls share seeds, so the two sets of results are dependent.',10)
label(46,388,'02    Processing cost of one complete receiver call',12,ink,True)
t=pd.read_csv('field_timing.csv').groupby(['dimension','method']).ns_per_symbol.median().unstack()
rows=[['Inputs','DFE + soft','NN2 + soft','NN2 + learned parity']]
for dim in [358,46]:
 rows.append([str(dim)]+[f'{t.loc[dim,m]:.1f} ns' for m in ('DFE','NN2soft','learned')])
table(402,rows,[53,218,355,557])
para(476,'Median process CPU time per received symbol for the first hop. A pinned AMD EPYC 9V74 core processed 200 blocks after five warm-ups. Receiver time includes online updates and decoding. The shorter window saves time for both receiver families. With 46 inputs, only the linear baseline falls below the nominal 100 ns symbol period in this implementation.',10)
label(46,567,'03    Design implication',12,ink,True)
para(589,'The 94-weight neural equalizer with soft Viterbi is a candidate for low-Doppler testing. The short linear DFE remains the stronger CPU reference and is preferable here at higher Doppler. Replacing the decoder with learned parity removes its trellis but incurs a separate error cost.',10.5)
para(666,'These comparisons are exploratory and conditional on the specified channel and code. Simulated trials and repeated snapshots from the same route have different statistical units. Results do not establish hardware energy savings, industrial safety or end-to-end latency guarantees.',10)
footer('https://doi.org/10.18419/DARUS-2507','Reproduction   /   FIELD.md and short_comparison.csv in the experiment archive')
pdf.save()
