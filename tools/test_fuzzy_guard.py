import json
import pathlib
import subprocess
import tempfile
import sys

root = pathlib.Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as d:
    d = pathlib.Path(d)
    tokens = ['apple','pear','山','水','123','+','(', '"','  x','if','不','非','无','not','false','（','special','未']
    (d/'tokenizer.json').write_text(json.dumps({'model':{'vocab':dict(zip(tokens,range(len(tokens))))}, 'added_tokens':[{'id':16,'special':True,'content':'special'}]}))
    good = d/'guard.bin'
    subprocess.run([sys.executable,str(root/'tools/build_fuzzy_vocab_guard.py'),str(d/'tokenizer.json'),str(good)],check=True)
    data = good.read_bytes()
    assert data == b'STFUZ002\x12\x00\x00\x00' + bytes([1,1,2,2]+[0]*14)
    for name, payload in [('badmagic',b'STFUZ001'+data[8:]),('short',data[:-1]),('badclass',data[:-1]+b'\x03')]:
        (d/name).write_bytes(payload)
    exe = d/'test'
    subprocess.run(['g++-14','-std=c++20','-Wall','-Wextra','-Werror','-g','-O1','-fsanitize=address,undefined','-fno-omit-frame-pointer','-fno-pie','-no-pie','-I'+str(root/'engine/include'),str(root/'engine/tests/spec/fuzzy_guard_test.cpp'),'-o',str(exe)],check=True)
    subprocess.run([str(exe),str(good),str(d/'badmagic'),str(d/'short'),str(d/'badclass')],check=True)
