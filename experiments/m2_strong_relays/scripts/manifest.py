"""Hashes of sources, inputs and outputs of the run, with the commit it was run from."""
from base import *
import platform,datetime,scipy
h=c1.sha; rel=lambda p:str(p.relative_to(ROOT2)); L=lambda d,g:sorted((ROOT2/d).glob(g))
src=L('scripts','*.py')+L('scripts','*.cpp')+[ROOT2/'config.json',ROOT2/'PROTOCOL.md']; m1=[c1.ROOT/'scripts'/f for f in ('common.py','receivers.cpp','train_receivers.py')]+[c1.ROOT/'config.json']
st=c1.git('status','--porcelain','--',*(str(p) for p in src+m1))
r=dict(experiment='m2_strong_relays',written=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),git_commit=c1.git('rev-parse','HEAD'),uncommitted_sources=st.splitlines(),python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,torch=torch.__version__,seeds=TAG2,
  sources={rel(p):h(p) for p in src},m1_sources={p.name:h(p) for p in m1},checkpoints={rel(p):h(p) for p in L('checkpoints','*.npz')},outputs={rel(p):h(p) for p in L('counts','*test*.npz')+L('results','*.csv')})
(ROOT2/'manifests'/'run.json').write_text(json.dumps(r,indent=1)+'\n'); print(len(r['checkpoints']),'checkpoints',len(r['outputs']),'outputs; uncommitted:',st or 'none')
