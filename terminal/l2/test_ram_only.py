import copy,unittest
from unittest.mock import patch
from l2 import reference_controller as c
from l2.managed_server import configure_session_storage

class RamOnlyTests(unittest.TestCase):
 def test_no_archive_or_preload_requests_in_ram_mode(self):
  with patch.multiple(c,ARCHIVE_ENABLED=False,engine_request=lambda *a,**kw:self.fail('archive request'),load_index=lambda:self.fail('read archive index'),save_index=lambda *_:self.fail('write archive index')):
   self.assertIsNone(c.handle_turn({'messages':[{'role':'user','content':'x'}]}))
   c.after_turn({'messages':[{'role':'user','content':'x'}]},True)
 def test_ram_mode_disables_spill_and_profile_writes(self):
  cfg={'env':{'STRATA_CONV_DISK':'0','STRATA_L2_WRITER_BUDGET_MIB':'1536'},'slot_save_path':'/do-not-touch','args':['--conversation-cache-mib','8192','--conversation-spill-dir','/do-not-touch','--expert-profile-save','/do-not-touch'],'user_args':['--conversation-spill-dir','/do-not-touch']}
  ram,_=configure_session_storage(cfg)
  self.assertTrue(ram);self.assertNotIn('slot_save_path',cfg);self.assertEqual(cfg['env']['STRATA_L2_WRITER_BUDGET_MIB'],'0')
  for key in ('args','user_args'):
   self.assertNotIn('--conversation-spill-dir',cfg[key]);self.assertNotIn('--expert-profile-save',cfg[key])
   self.assertEqual(cfg[key][cfg[key].index('--conversation-spill-mib')+1],'0')
 def test_disk_mode_is_unchanged(self):
  cfg={'env':{'STRATA_CONV_DISK':'1'},'slot_save_path':'/archive','args':['--conversation-spill-dir','/spill']};before=copy.deepcopy(cfg)
  ram,_=configure_session_storage(cfg);self.assertFalse(ram);self.assertEqual(cfg,before)
