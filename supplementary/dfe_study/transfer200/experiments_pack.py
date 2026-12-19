"""Pack or restore follow-up count files beside the experiment sources."""
import zipfile,sys
from pathlib import Path
for label,patterns in [('training',['small_*npz','nominal_sweep.npz']),('urban',['urban_*npz','acq_*npz']),('teaching',['teacher_*npz','qos_*npz','coded_*npz','codedgrid_*npz'])]:
 p=Path('experiments_'+label+'.zip')
 if '--restore' in sys.argv:
  with zipfile.ZipFile(p) as z:
   for name in z.namelist():
    assert Path(name).name==name and name.endswith('.npz')
    Path(name).write_bytes(z.read(name))
 else:
  with zipfile.ZipFile(p,'w') as z:
   for pat in patterns:
    for a in sorted(Path('.').glob(pat)):z.write(a)
