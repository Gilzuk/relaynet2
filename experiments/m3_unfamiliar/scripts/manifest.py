"""Hashes of sources, inputs and outputs of the run, with the commit it was run from."""
from m3 import *
import platform,datetime,scipy
h=c1.sha; rel=lambda p:str(p.relative_to(ROOT3)); L_=lambda d,g:sorted((ROOT3/d).glob(g)); M2=ROOT3.parent/'m2_strong_relays'; M1=ROOT3.parent/'m1_pilot_selector'
src=L_('scripts','*.py')+L_('scripts','*.cpp')+[ROOT3/'config.json',ROOT3/'PROTOCOL.md']; dep=[M2/'scripts'/f for f in ('base.py','train.py','strong.cpp')]+[M2/'config.json']+[M1/'scripts'/f for f in ('common.py','receivers.cpp','train_receivers.py')]+[M1/'config.json']
r=dict(experiment='m3_unfamiliar',written=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),protocol_commit='75c36831',git_commit=c1.git('rev-parse','HEAD'),uncommitted_sources=c1.git('status','--porcelain','--',*(str(p) for p in src+dep)).splitlines(),python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,torch=torch.__version__,seeds=TAG3,
  sources={rel(p):h(p) for p in src},reused={str(p.relative_to(ROOT3.parent)):h(p) for p in dep},checkpoints={rel(p):h(p) for p in L_('checkpoints','*.pkl')},outputs={rel(p):h(p) for p in L_('counts','test*.npz')+L_('results','*.csv')+L_('results','*.json')})
(ROOT3/'manifests').mkdir(exist_ok=True); (ROOT3/'manifests'/'run.json').write_text(json.dumps(r,indent=1)+'\n'); print(len(r['outputs']),'outputs; uncommitted:',r['uncommitted_sources'] or 'none')
