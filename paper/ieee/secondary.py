"""Secondary analyses for the journal paper. Run with Python from any directory."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path(__file__).resolve().parent / "figures"
data = out.parents[2] / "supplementary/dfe_study"
r,s = [pd.read_csv(data/f"review_checks_part_{p}.csv") for p in "rs"]
for df in (r,s):
    df["ber"] = df.errors / df.bits
r["relay"] = r.relay_errors / r.bits
p = r.pivot(index="block", columns=["method","seed"], values="ber")
assert len(p)==1000 and not p.isna().any().any()
fb = p["PC-MLP + feedback"]
ls = p["Blind warm DFE (20 samples)"]
assert list(fb)==list(ls)==[11,22,33]
def ci(x):
    w = t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    return x.mean(), x.mean()-w, x.mean()+w

rows=[]
for seed in fb:
    a,b,c=ci(fb[seed]-ls[seed])
    rows.append(f"{seed} & {ls[seed].mean():.6f} & {fb[seed].mean():.6f} & ${a:.6f}$ & [${b:.6f}$, ${c:.6f}$] "+r"\\")
print(*rows,sep="\n")
(out/"seed_rows.tex").write_text("\n".join(rows)+"\n")
a,b,c=ci(fb.mean(axis=1)-p["Oracle nonlinear DFE, blind phase"][0])
q=s.groupby(["saturation","block","method"]).ber.mean().unstack()
assert q.shape==(1000,5) and not q.isna().any().any()
m=q.loc[.45,"MLP retrained hard"]
d=q.loc[.45,"Nonlinear DFE midpoint"]
assert len(m)==len(d)==200
v={"PairDelta":f"{a:+.6f}", "PairLo":f"{b:+.6f}","PairHi":f"{c:+.6f}",
   "WinM":str(sum(m<d)),"WinD":str(sum(d<m))}
for k,x in [("M",m),("D",d)]:
    for n,u in [("Mean",x.mean()),("Med",x.median()),("Tail",x.nlargest(20).mean())]:
        v[k+n]=f"{u:.5f}"
    print(k,[(e,sum(x>e)) for e in (.05,.1)])
(out/"secondary.tex").write_text("".join(r"\newcommand{\sec"+k+"}{"+x+"}\n" for k,x in v.items()))
print(v)
rows=[]
for a,g in q.groupby(level=0):
    y=g.mean()
    rows.append((""+str(a) if np.isfinite(a) else r"$\infty$")+" & "+" & ".join(f"{y[k]:.5f}" for k in ["DFE damped","Nonlinear DFE midpoint","MLP frozen hard","MLP retrained hard"])+r"\\")
(out/"sat_rows.tex").write_text("\n".join(rows)+"\n")
plt.rcParams.update({"font.size":8,"font.family":"DejaVu Sans","pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
blue,red="#155db1","#bb4e12"
fig,(ax,bx)=plt.subplots(1,2,figsize=(7.05,2.53),layout="constrained")
for x,color,style,label in [(m,blue,"-","Retrained MLP"),(d,red,"--","Nonlinear DFE")]:
    ax.step(np.r_[0,np.sort(x)],np.arange(200,-1,-1)/200,where="post",color=color,ls=style,label=label,lw=1.55)
ax.set(xlabel="Block BER threshold",ylabel="Fraction of blocks above threshold",yscale="log",xlim=(0,max(d.max(),m.max())*1.02),ylim=(.004,1.1))
ax.legend(frameon=False)
ax.set_title("(a) Empirical exceedance probability",fontsize=9)
l,h=.02,max(d.max(),m.max())*1.1
bx.plot([l,h],[l,h],color=".35",lw=.85,ls="--")
for mask,color,label in [(m<d,blue,"MLP lower"),(d<m,red,"DFE lower")]:
    bx.scatter(d[mask],m[mask],color=color,s=9,alpha=.7,label=f"{label} ({mask.sum()})",linewidths=0)
bx.set(xscale="log",yscale="log",xlim=(l,h),ylim=(l,h),xlabel="Nonlinear DFE block BER",ylabel="Retrained MLP block BER")
for axis in (bx.xaxis,bx.yaxis):
    axis.set_ticks([.025,.05,.1,.2],["0.025","0.05","0.10","0.20"])
    axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
bx.legend(frameon=False,loc="upper left",fontsize=7)
bx.set_title("(b) Paired blocks",fontsize=9)
for x in [ax,bx]:
    x.grid(alpha=.18)
    x.set_axisbelow(True)
fig.savefig(out/"block_tail.pdf",metadata={"CreationDate":None})
plt.close(fig)
fig,ax=plt.subplots(figsize=(3.55,2.6),layout="constrained")
for i,(name,label,color) in enumerate([
    # Same mapping as the other figures: blue learned, orange family-based, gray exact-channel references.
    ("Oracle linear DFE","Linear DFE, exact taps",".45"),
    ("MLP-IQ hard","MLP-IQ (161)",blue),
    ("PC-MLP","PC-MLP (171)",blue),
    ("Damped DFE (0.3, 0.2)","Fixed DFE (6)",red),
    ("Analytic DFE","Analytic DFE (5)",red),
    ("Blind warm DFE (20 samples)","LS-DFE (16)",red),
    ("PC-MLP + feedback","PC-MLP + FB (171)",blue),
    ("Oracle nonlinear DFE, blind phase","NL DFE, exact taps",".45"),
    ("Oracle MLSE","MLSE",".45"),("Oracle bit-MAP BCJR","Bit-MAP BCJR",".45")]):
    x=r[r.method==name]
    ax.barh(-i,x.relay.mean(),color=color,height=.62)
    ax.text(x.relay.mean()+.0015,-i,f"{x.ber.mean():.5f}",va="center",fontsize=7)
    ax.text(-.002,-i,label,ha="right",va="center",fontsize=7)
ax.set(xlabel="Relay BER (labels give destination BER)",yticks=[],xlim=(0,.11),xticks=[0,.025,.05,.075,.1])
ax.tick_params(labelsize=7)
fig.savefig(out/"relay_comparison.pdf",metadata={"CreationDate":None})

# The linear channel is a categorical endpoint. No interpolation across A.
fig,(ax,bx)=plt.subplots(1,2,figsize=(7.08,2.95),layout="constrained")
levels=q.index.levels[0]
assert list(levels)==[.45,.7,1.2,2.4,np.inf]
idx=np.arange(5)
for k,label,color,marker,style in [
    ("DFE damped","Fixed DFE","#575964","s","--"),
    ("MLP frozen hard","Frozen MLP","#689acb","^",":"),
    ("Nonlinear DFE midpoint","Nonlinear DFE",red,"D","-."),
    ("MLP retrained hard","Retrained MLP",blue,"o","-")]:
    y,lo,hi=np.array([ci(q.loc[a,k]) for a in levels]).T
    ax.errorbar(idx,y,yerr=[y-lo,hi-y],label=label,color=color,marker=marker,ms=4,ls=style,capsize=2,lw=1.25)
ax.set(yscale="log",ylim=(.018,.36),ylabel="Mean destination BER")
ax.set_yticks([.02,.03,.05,.1,.2,.3],["0.02","0.03","0.05","0.10","0.20","0.30"])
ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.legend(fontsize=7,frameon=False,loc="upper right")
ax.set_title("(a) Absolute error rates",fontsize=9)
bx.axhline(0,color="black",lw=.85,ls="--")
bx.axhspan(-7,0,color=blue,alpha=.065)
bx.axhspan(0,6,color=red,alpha=.06)
for i,a in enumerate(levels):
    g=q.loc[a]
    y,lo,hi=np.array(ci(g["MLP retrained hard"]-g["Nonlinear DFE midpoint"]))*1000
    print(a,y,lo,hi)
    bx.errorbar(i,y,yerr=[[y-lo],[hi-y]],fmt="o",color=blue if hi<0 else red if lo>0 else ".4",capsize=3,lw=1.5,ms=5)
bx.set_ylim(-7,6)
bx.set_ylabel("BER difference × 1,000")
bx.text(.04,.92,"Nonlinear DFE lower",transform=bx.transAxes,color=red,fontsize=7.4)
bx.text(.36,.08,"Retrained MLP lower",transform=bx.transAxes,color=blue,fontsize=7.4)
bx.set_title("(b) Retrained MLP minus nonlinear DFE",fontsize=9)
for x in [ax,bx]:
    x.set_xticks(idx,["0.45","0.70","1.20","2.40","∞"])
    x.set(xlabel="Rapp saturation level A",xlim=(-.32,4.32))
    x.grid(axis="y",alpha=.18)
    x.set_axisbelow(True)
fig.savefig(out/"saturation_sweep.pdf",metadata={"CreationDate":None})
fig.savefig(out/"saturation_sweep.png",dpi=270)
