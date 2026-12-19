"""Arithmetic per transport block in side.py. See COST.md for conventions."""
from pathlib import Path
import csv,hashlib
p=Path(__file__).parent
degrees=[8, 10, 8, 10, 4, 6, 6, 6, 4, 5, 5, 5, 4, 5, 5, 4, 5, 5, 4, 4, 4, 4, 3, 4, 4, 3, 5, 3, 4, 3, 5, 3, 4, 4, 4, 4, 4, 3, 4, 4, 4, 4]
E=sum(degrees);M=len(degrees)
Z=112; I=8
assert (E,M)==(197,42)
P=192;D=1152;A=2*P;B=2*D
rows=[]
def add(stage,name,m,a,d=0,t=0):
 rows.append([stage,name,m,a,d,t])
add('common','Pilot complex LS product',4*P,2*P)
add('common','Three tap smoothing',6*P,4*P)
add('common','Time interpolation',4*D,2*D)
add('common','Matched filter',4*D,2*D)
add('common','Precomputed signed LLR gain',B,0)
add('extra','Pilot equalization',6*P,4*P,A)
add('extra','Pilot tanh features',A,0,0,2*A)
add('extra','Form normal equations',6*A,6*(A-1)+A+2)
add('extra','Solve by two by two elimination',2,2,3)
add('extra','Data normalization',2*D,2*D,B)
add('extra','Data tanh features',B,0,0,2*B)
add('extra','Readout and rescaled residual',3*B,2*B)
for key in ['common','extra','combined']:
 total=[sum(r[i] for r in rows if r[0]==key or (key=='combined' and r[0] in ('common','extra'))) for i in range(2,6)]
 print(key,total);rows.append(['total',key,*total])
with (p/'receiver_ops.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['scope','operation','real_mul','real_add_sub','real_div','tanh']);w.writerows(rows)
e=E*Z*I;c=M*Z*I
ldpc={'edge_visits':e,'LLR_add_sub':2*e,'min_comparisons':2*(e-c),'minimum_scalings':2*c,'sign_tests':e,'hard_decisions':10*Z*I,'absolute_values_in_source':3*e,'dense_sign_matrix_muls':e*Z,'dense_sign_matrix_adds':e*(Z-1),'elementwise_sign_muls':e}
print(ldpc)
with (p/'decoder_ops.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['item','per_decode']);w.writerows(ldpc.items())
