"""Requires the two original local inputs, not included here. No row-level outputs."""
import unittest,sys,subprocess,json,tempfile
from pathlib import Path
source,participants=[Path(sys.argv.pop(1)).resolve() for i in range(2)];here=Path(__file__).resolve().parent
class Demography(unittest.TestCase):
    def test_age(self):
        self.assertTrue((here/'sample.py').is_file(),'missing age summary')
        def run(p): return subprocess.run([sys.executable,'-B',str(here/'sample.py'),str(source),str(p)],capture_output=True,text=True)
        a=run(participants);self.assertEqual(a.returncode,0)
        s=json.loads(a.stdout);self.assertEqual(set(s),{'n','min','max','mean','sample_sd'})
        self.assertEqual((s['n'],s['min'],s['max']),(17,19,30))
        self.assertAlmostEqual(s['mean'],25.5294117647);self.assertAlmostEqual(s['sample_sd'],3.1248529377)
        with tempfile.TemporaryDirectory() as tmp:
            other=Path(tmp)/'changed.tsv';other.write_bytes(participants.read_bytes()+b'!')
            b=run(other);self.assertNotEqual(b.returncode,0);self.assertEqual(b.stdout,'')
if __name__=='__main__':unittest.main()
