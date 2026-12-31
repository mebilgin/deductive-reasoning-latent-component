"""Lock the selected processed-data release; reject mismatched upstream tables, images or manuscript values."""
import json,sys,hashlib,math,re
from pathlib import Path
wd=Path(__file__).resolve().parent
meta=json.loads((wd/'inputs.json').read_text());phase=sys.argv[1]
if not __debug__:raise RuntimeError('Run without -O')
if phase=='inputs':
    for name,h in meta['files'].items():
        loc=Path(sys.argv[2])/name
        if not loc.is_file() or hashlib.sha256(loc.read_bytes()).hexdigest()!=h:raise ValueError('Input absent or differs: '+name)
    print(len(meta['files']),'locked inputs verified')
else:
    for file in ('transfer','secondary','additional','sensitivity'):
        x=json.loads((wd/'generated'/(file+'.json')).read_text())
        if file=='additional':assert x['image_aggregate']==meta['combined_nii']
        for path,val in json.loads((wd/'expected.json').read_text())[file].items():
            node=x
            for k in path.split('/'):node=node[k]
            assert math.isclose(node,val,abs_tol=1.e-7,rel_tol=1.e-7),(file,path,node,val)
    print('Locked endpoints verified.')
    if phase=='pdf':
        log=(wd/'main.log').read_text(errors='replace')
        assert (wd/'main.pdf').read_bytes()[:4]==b'%PDF'
        assert not re.search(r'Overfull|undefined references|undefined citations|Citation .*undefined|Reference .*undefined|Missing character',log,re.I)
        print('PDF log checks passed.')
