import sys
from pathlib import Path
import analysis as a
import sensitivity

def main():
    if not __debug__: raise RuntimeError('Run without -O; assertions are integrity checks')
    v=Path(sys.argv[1]).resolve();d=a.load(v);out=Path(__file__).resolve().parent/'generated';out.mkdir(exist_ok=True)
    for name,calc in [('sensitivity',sensitivity.calculate),('secondary',a.secondary),('additional',a.additional),('transfer',a.transfer)]:
        if len(sys.argv)>2 and sys.argv[2]!=name:continue
        obj=calc(d);(out/(name+'.json')).write_text(a.dumps(obj)+'\n',encoding='utf-8');print(name,'OK',flush=True)

if __name__=='__main__':main()
