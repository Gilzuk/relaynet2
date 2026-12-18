"""One exploratory window ablation and independent replay on seeds 200-399."""
from pathlib import Path
import subprocess,sys
import service as sv
from factory_link import one,s,pd
def switch():
 source=Path('implementation.cpp').read_text()
 for old,new in [('D=358','D=46'),('i<129','i<17'),('t+i-16','t+i-4'),('i<100','i<12'),('x[258+i]','x[34+i]')]:
  assert source.count(old)==1
  source=source.replace(old,new)
 Path('smallfactory.cpp').write_text(source)
 subprocess.run('g++ -O3 -std=c++17 -march=native -ffast-math -shared -fPIC smallfactory.cpp -o smallfactory.so'.split(),check=True)
 lib=sv.ct.CDLL('./smallfactory.so')
 new=lib.run;new.argtypes=sv.run.argtypes;new.restype=None
 sv.run=new
if __name__=='__main__':
 cols='trial length width hz db method DS_ns clusters relay_errors dest_errors bad_frames'.split()
 for size,subset in [(358,range(200,400)),(46,range(400))]:
  if size==46:switch()
  rows=[]
  with s.Pool(6) as pool:
   for L,B in [(120,60),(300,150)]:
    for hz in (5,20,70):
     for r in pool.map(one,[(b,L,B,hz) for b in subset],chunksize=3):rows+=r
     print(size,L,hz,len(rows),flush=True)
  pd.DataFrame(rows,columns=cols).to_csv(f'factory_{size}.csv',index=False)
