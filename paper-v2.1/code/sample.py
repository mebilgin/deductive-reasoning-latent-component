"""Check age at first session against an exact public release; emit only statistics for the whole sample."""
import csv, hashlib, json, statistics, sys
from pathlib import Path
source,demographics=map(Path,sys.argv[1:])
manifest=json.loads((Path(__file__).resolve().parent/'v2.lock.json').read_text())['files']
key=next(k for k in manifest if k.endswith('/metadata_schaefer100_qc.csv'))
def checked(path,digest,sep):
    data=path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=digest: raise SystemExit('File does not match the pinned release')
    return list(csv.DictReader(data.decode('utf-8-sig').splitlines(),delimiter=sep))
m=checked(source/key,manifest[key],',')
d=checked(demographics,'1dcae6da4bd0de21771618939f58e4b65cc3150a85bc944ad6e94ee17770f379','\t')
keys={r['subject'] for r in m if r['usable_main'].lower()=='true'}
if len(d)!=len(keys) or {r['participant_id'] for r in d}!=keys: raise SystemExit('Cohort mismatch')
age=[int(r['age']) for r in d]
print(json.dumps(dict(n=len(age),min=min(age),max=max(age),mean=statistics.mean(age),sample_sd=statistics.stdev(age))))
