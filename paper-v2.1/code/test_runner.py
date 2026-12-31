"""Integration check on a real, reduced derivative tree. Tests do not send trial data anywhere."""
import sys, unittest, tempfile, shutil, subprocess, json, hashlib
from pathlib import Path
DATA=Path(sys.argv.pop(1)).resolve(); HERE=Path(__file__).resolve().parent
class Runner(unittest.TestCase):
    def test_detects_drift(self):
        self.assertTrue((HERE/'run.py').is_file(),'missing locked runner')
        with tempfile.TemporaryDirectory() as tmp:
            v=Path(tmp)/'data';shutil.copytree(DATA,v);work=Path(tmp)/'outputs'
            def launch():return subprocess.run([sys.executable,'-B',str(HERE/'run.py'),str(v),str(work),'--check-only'],capture_output=True,text=True)
            ok=launch();self.assertEqual(ok.returncode,0,ok.stderr);self.assertFalse(work.exists())
            with (v/'regions.npz').open('ab') as f:f.write(b'!')
            fail=launch();self.assertNotEqual(fail.returncode,0);self.assertIn('regions.npz',fail.stderr);self.assertFalse(work.exists())
    def test_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            work=Path(tmp)/'new-run'
            subprocess.run([sys.executable,'-B',str(HERE/'run.py'),str(DATA),str(work)],check=True)
            self.assertTrue((work/'verified.json').is_file(),'missing complete replay receipt')
            report=json.loads((work/'verified.json').read_text())
            self.assertEqual(report['tests'],{'core':9,'followup':6,'network':2})
            self.assertEqual(report['verified_inputs'],29)
            self.assertEqual(report['matched_tex'],11)
            self.assertEqual(len(report['exact_json_values']),4)
            self.assertTrue(all(report['exact_json_values'].values()))
            self.assertEqual(len(report['artifact_match']),18)
            self.assertTrue(all((work/'generated'/name).is_file() for name in report['artifact_match']))
            self.assertTrue((work/'generated/transfer.json').is_file())
            ret=subprocess.run([sys.executable,'-B',str(HERE/'run.py'),str(DATA),str(work)],capture_output=True)
            self.assertNotEqual(ret.returncode,0)
    def test_locked_json(self):
        import run
        self.assertTrue(hasattr(run,'semantic_match'),'need semantic check for JSON whitespace change')
        value={'n':17,'gain':0.08565115938407623}; compact=json.dumps(value,sort_keys=True,separators=(',',':')).encode()
        digest=hashlib.sha256(compact).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'result.json';p.write_text(json.dumps(value,indent=2)+'\n')
            self.assertTrue(run.semantic_match(p,digest))
            value['gain']+=0.0000001;p.write_text(json.dumps(value))
            self.assertFalse(run.semantic_match(p,digest))
if __name__=='__main__':unittest.main(verbosity=2)
