import matplotlib.pyplot as plt,numpy as np,pandas as pd
s=pd.read_csv('summary.csv')
c=pd.read_csv('contrasts.csv').query("metric=='relay' and baseline=='DFE'")
f=plt.figure(figsize=(8.5,10.2));dark='#18304a';rust='#bb4825';teal='#047868'
def txt(x,y,label,size=10,b=False,color=dark):
 f.text(x,y,label,fontsize=size,color=color,weight='bold' if b else 'normal')
txt(.08,.945,'RELAYNET    /    SINGLE-CARRIER STUDY                                 PILOT-TRAINED RESIDUAL',10,True,teal)
txt(.08,.893,'Does a small network improve the DFE?',21,True)
txt(.08,.84,'The four-unit correction increased mean relay BER in 12 of 14 settings. In the two\nremaining settings, the paired intervals included zero. No LDPC feedback was used.',11)
a=f.add_axes([.17,.515,.745,.247])
for i,hz in enumerate([5,20,70]):
 d=c.query('length==120 and A==1.2 and hz==@hz')
 a.errorbar(d.snr+i*.18-.18,d.delta*1000,yerr=np.vstack((d.delta-d.low,d.high-d.delta))*1000,fmt=['o','s','^'][i],label=f'{hz} Hz',capsize=4,color=[dark,rust,teal][i])
a.axhline(0,color='gray',lw=.8);a.spines[['top','right']].set_visible(False);a.set_xticks([10,14,18]);a.set_xlabel('Nominal SNR per hop (dB)');a.set_ylabel('Extra relay errors per 1,000 bits');a.legend(frameon=False,ncol=3,fontsize=9);a.set_ylim(-1,8)
txt(.08,.795,'Neural correction minus DFE   /   120 × 60 m hall   /   A = 1.2',11,True)
txt(.08,.423,'Positive values favor the plain DFE. Bars show pointwise 95% paired bootstrap intervals.',9)
txt(.08,.38,'14 dB per hop   /   20 Hz   /   120 × 60 m hall   /   A = 1.2',12,True)
for x,l in zip([.08,.36,.54,.72],['Relay rule','Relay BER','Dest. BER¹','Units / bit²']):txt(x,.342,l,10,True,teal)
for i,(_,r) in enumerate(s.query('length==120 and hz==20 and snr==14 and A==1.2').iterrows()):
 for x,l in zip([.08,.36,.54,.72],['DFE + '+r.method if i else 'DFE',f'{r.relay_BER:.6f}',f'{r.dest_BER:.6f}',f'{r.units_per_correct_dest_bit:.1f}']):txt(x,.309-i*.029,l,10,i==2)
txt(.08,.176,'¹ Destination BER with a fixed linear DFE on an independent static TDL-D second hop.\n² Relay arithmetic per correct destination bit. Each listed primitive has unit weight, including tanh.\n   This optimistic proxy excludes memory traffic and destination processing.',9)
txt(.08,.09,'200 paired trials per setting   /   15,904 payload bits per trial   /   4,096 pilots   /   12-symbol lookahead',9,True,teal)
txt(.08,.055,'Simulated factory links. The separate sensitivity folder covers a smaller learning rate on fresh trials.',9)
f.savefig('RelayNet_Residual_DFE.pdf');f.savefig('preview.png',dpi=80)
