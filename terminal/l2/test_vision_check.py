import unittest
import io
import json
import contextlib
from pathlib import Path
import tempfile
import hashlib
from unittest import mock
from l2 import manual_compare,test_runtime_config
from l2 import vision_check
class VisionCheck(unittest.TestCase):
 def test_fixture_and_plan_need_no_model(self):
  self.assertTrue(vision_check.fixture_png().startswith(b'\x89PNG\r\n\x1a\n'))
  cfg={'vision':{'gpu':True,'expert_lease':True}}
  plan=vision_check.plan(cfg)
  self.assertEqual(plan['suite'],'vision-lease-v1');self.assertFalse(plan['automatic_tests'])
  self.assertEqual(len(plan['checks']),4)
 def test_missing_or_cpu_vision_rejected(self):
  for cfg in ({},{'vision':{'gpu':False,'expert_lease':True}},{'vision':{'gpu':True}}):
   with self.assertRaises(ValueError):vision_check.plan(cfg)
 def test_vision_uses_fresh_cache_long_budget_and_rejects_short_restored_output(self):
  for tokens,expected in ((3072,'passed'),(100,'invalid')):
   with self.subTest(tokens=tokens),tempfile.TemporaryDirectory() as t:
    root=Path(t);exe=root/'engine';exe.write_bytes(b'engine');seed=root/'seed';seed.write_bytes(b'seed')
    cfg={'exe':str(exe),'args':['--expert-profile',str(seed)],'env':{},
         'vision':{'gpu':True,'expert_lease':True,'cache_parent':'daily-cache'}}
    def phase(*args,**kwargs):
     trial=args[1];folder=args[3];folder.mkdir()
     self.assertNotEqual(trial['vision']['cache_parent'],'daily-cache')
     self.assertEqual(args[6],86500)
     (folder/'engine.log').write_text('')
     (folder/'server.log').write_text('VISION_LEASE state=held borrowed\nVISION_LEASE state=idle restored\n')
     return {'status':'passed','cases':[{'timings':{'predicted_n':64}},{'timings':{'predicted_n':tokens}}]}
    with mock.patch.object(vision_check.runner,'check_environment'),mock.patch.object(vision_check.runner,'run_phase',side_effect=phase),mock.patch.object(vision_check.time,'monotonic',return_value=100),contextlib.redirect_stdout(io.StringIO()):
     result=vision_check.run(root,cfg,root,8096,{'engine_sha256':hashlib.sha256(b'engine').hexdigest(),'budget_s':86400})
    self.assertEqual(result['status'],expected)
    self.assertEqual(cfg['vision']['cache_parent'],'daily-cache')
 def test_manual_vision_plan_does_not_stop_or_start_anything(self):
  with tempfile.TemporaryDirectory() as t:
   _,profile,_=test_runtime_config.RuntimeConfiguration().fixture(Path(t))
   out=io.StringIO()
   with mock.patch.object(manual_compare.subprocess,'run') as run,mock.patch.object(manual_compare.subprocess,'Popen') as popen,contextlib.redirect_stdout(out):
    self.assertEqual(manual_compare.main(['--profile',str(profile),'--vision-check','--plan']),0)
   run.assert_not_called();popen.assert_not_called()
   self.assertEqual(json.loads(out.getvalue())['suite'],'vision-lease-v1')
if __name__=='__main__':unittest.main()
