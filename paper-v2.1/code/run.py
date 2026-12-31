"""Refit from reduced processed inputs without writing into the supplied data or source tree."""
from pathlib import Path
import argparse, hashlib, json, os, re, shutil, subprocess, sys
HERE=Path(__file__).resolve().parent

def semantic_match(path,digest):
    obj=json.loads(path.read_bytes())
    canon=json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    return hashlib.sha256(canon).hexdigest()==digest

def main():
    if not __debug__:raise RuntimeError('Run without -O')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path);p.add_argument('destination',type=Path)
    p.add_argument('--check-only',action='store_true',help='Check inputs without creating outputs.')
    args=p.parse_args(); data=args.data.resolve(); out=args.destination.absolute()
    if out.exists() or out.is_symlink():raise FileExistsError('Choose a new destination')
    if out.resolve().is_relative_to(data) or out.resolve().is_relative_to(HERE):
        raise ValueError('Write outside the data and code directories')
    os.umask(0o077)
    for key in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
    os.environ.pop('PYTHONOPTIMIZE',None);os.environ['PYTHONDONTWRITEBYTECODE']='1'
    def run(root,*cmd):
        subprocess.run([sys.executable,'-B','-Werror::RuntimeWarning',*map(str,cmd)],cwd=root,check=True)
    run(HERE,'verify.py','inputs',data)
    if args.check_only:return
    out.mkdir(mode=0o700)
    def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
    refs=('followup/results.json','followup/network.json')
    for name in ('analysis.py','sensitivity.py','verify.py','compute.py','test_release.py','render.py',
                 'inputs.json','expected.json','followup/inputs.json','followup/test_followup.py',
                 'followup/test_net.py','followup/followup.py','followup/netcheck.py',*refs):
        (out/name).parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(HERE/name,out/name)
    shutil.copyfile(out/'analysis.py',out/'followup/analysis.py')
    # No generated results are copied; the two supplemental JSONs are locked test references only.
    if (out/'generated').exists():raise RuntimeError('Old outputs in new destination')
    run(out,'compute.py',data);run(out,'verify.py','outputs')
    tests={}
    for key,script,count in [('core','test_release.py',9),('followup','followup/test_followup.py',6),('network','followup/test_net.py',2)]:
        proc=subprocess.run([sys.executable,'-B','-Werror::RuntimeWarning',script,str(data)],cwd=out,
                            text=True,stderr=subprocess.STDOUT,stdout=subprocess.PIPE)
        print(proc.stdout,flush=True);proc.check_returncode()
        n=re.search(r'Ran (\d+) tests? in ',proc.stdout)
        if not n or int(n[1])!=count or not proc.stdout.strip().endswith('OK'):raise RuntimeError('Missing or skipped tests: '+key)
        tests[key]=int(n[1])
    for name in refs:
        if sha(out/name)!=sha(HERE/name):raise RuntimeError('Reference changed: '+name)
    locks=json.loads((HERE/'outputs.lock.json').read_text())
    same={name:sha(out/'generated'/name)==v for name,v in locks.items()}
    if not all(ok for n,ok in same.items() if n.endswith('.tex')): raise RuntimeError('Table content drift')
    inputs=json.loads((HERE/'inputs.json').read_text())['files']
    run(HERE,'verify.py','inputs',data)
    json_locks=json.loads((HERE/'json.lock.json').read_text())
    values={n:semantic_match(out/'generated'/n,h) for n,h in json_locks.items()}
    report=dict(exact_json_values=values,scope='Processed matrices and saved regional summaries. Not raw fMRI or a new image extraction.',
        verified_inputs=len(inputs),tests=tests,matched_tex=sum(n.endswith('.tex') and ok for n,ok in same.items()),
        locked_endpoints=sum(map(len,json.loads((HERE/'expected.json').read_text()).values())),
        artifact_match=same,followup='Recomputed in tests and compared to two required reference JSON files.',
        byte_differences=[n for n,ok in same.items() if not ok])
    (out/'verified.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('Locked numerical checks complete. Byte matches:',sum(same.values()),'/',len(same))
    print('Exact parsed JSON matches:',sum(values.values()),'/',len(values))
    if not all(values.values()): print('Review numerical differences before use.')
    if not all(same.values()):print('Byte differences (see JSON comparison and README):',report['byte_differences'])
if __name__=='__main__':main()
