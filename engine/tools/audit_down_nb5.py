#!/usr/bin/env python3
"""Audit actual VEX object disassembly: full tile incl. init/exit, CFG backedges."""
import csv,re,sys
from pathlib import Path
reg=re.compile(r'\b[xyz]mm(\d+)\b')
for file in map(Path,sys.argv[1:]):
    trace=[]; results=[]
    for sec in re.split(r'(?m)^Disassembly of section ',file.read_text())[1:]:
        m=re.search(r'down_nb5_(quad|pair)ILi(\d+)E',sec)
        if not m:continue
        kind,nt=m[1],int(m[2]);ins=[]
        for line in sec.splitlines():
            m=re.match(r'\s*([0-9a-f]+):\s+((?:[0-9a-f]{2} )+)\s*(.*)',line)
            if not m:continue
            addr=int(m[1],16);code=m[2].strip();op=m[3].replace('{vex} ','').replace('{evex} ','').strip();parts=op.split(None,1)
            if not parts:continue
            mn=parts[0]; operands=parts[1] if len(parts)>1 else '';args=operands.split(',');regs=lambda x:{int(i) for i in reg.findall(x)}
            u=regs(operands);d=set()
            if mn.startswith('v') and args and re.fullmatch(r'[xyz]mm\d+',args[0]):
                d=regs(args[0]);u=regs(','.join(args[1:]))
                if mn.startswith(('vfmadd','vpdpwssd')):u|=d
                if mn in ('vxorps','vpxor') and len(args)==3 and args[1]==args[2]:u=set()
            if mn=='vzeroupper':d=set(range(16))
            ins.append((addr,code,mn,operands,u,d))
        idx={x[0]:i for i,x in enumerate(ins)};succ=[];inner=[]
        for i,(addr,code,mn,op,u,d) in enumerate(ins):
            nexts=[]
            if mn.startswith('j'):
                target=int(op.split()[0],16);nexts.append(idx[target]);
                if mn!='jmp' and i+1<len(ins):nexts.append(i+1)
                if mn in ('jne','jnz') and i and ins[i-1][2]=='dec' and target<addr:inner.append((idx[target],i))
            elif not mn.startswith('ret') and i+1<len(ins):nexts.append(i+1)
            succ.append(nexts)
        li=[set() for _ in ins];lo=[set() for _ in ins]
        changed=True
        while changed:
            changed=False
            for i in reversed(range(len(ins))):
                a=set().union(*(li[j] for j in succ[i]));b=ins[i][4]|(a-ins[i][5]);
                if a!=lo[i] or b!=li[i]:lo[i]=a;li[i]=b;changed=True
        zeros=[i for i,x in enumerate(ins) if x[2]=='vxorps' and x[3]=='ymm0,ymm0,ymm0']
        assert len(zeros)==1,(file,kind,nt,zeros)
        start=zeros[0]
        stores=[i for i,x in enumerate(ins) if x[2] in ('vmovq','vmovups') and 'PTR [' in x[3].split(',')[0] and reg.search(x[3])]
        assert len(stores)==nt,(file,nt,stores)
        end=stores[-1];body=ins[start:end+1]
        if kind=='quad':
            assert len(inner)==1,(file,kind,nt,inner);b0,b1=inner[0];block=ins[b0:b1+1];factor=5
        else:
            assert not inner and not any(x[2].startswith('j') for x in body),(file,kind,nt,inner);block=body;factor=1
        count=lambda pred:sum(pred(x) for x in block)*factor
        lut=count(lambda x:x[2]=='vpbroadcastq' and '[' in x[3]);qload=count(lambda x:x[2]=='vmovdqa' and '[' in x[3]);dp=count(lambda x:x[2]=='vpdpwssd');madd=count(lambda x:x[2]=='vpmaddwd');fma=count(lambda x:x[2].startswith('vfmadd'));hints=count(lambda x:x[2]=='prefetcht0')
        hadd=sum(x[2]=='vphaddd' for x in ins);perm=sum(x[2]=='vpermd' for x in ins)
        has_frame=any(x[2]=='mov' and x[3]=='rbp,rsp' for x in ins[:start]);stack=[x for x in ins if reg.search(x[3]) and (re.search(r'\[rsp(?:\+|\-|\])',x[3]) or (has_frame and re.search(r'\[rbp(?:\+|\-|\])',x[3])))];peak=max(max(len(li[i]),len(lo[i])) for i in range(start,end+1));union=max(len(li[i]|lo[i]) for i in range(start,end+1))
        rows=4 if kind=='quad' else 2
        assert (lut,qload,dp,madd,hadd,perm,len(stack),hints)==(rows*32*5,nt*8*5,rows*nt*4*5,rows*nt*4*5,0,0,0,0 if kind=='quad' else 4),(file,nt,lut,qload,dp,madd,hadd,perm,stack,hints)
        assert all(x[1].startswith(('c4','c5')) for x in body if x[2]=='vpdpwssd') and peak<=16
        assert not any(x[1].startswith('62 ') and reg.search(x[3]) for x in body), (file,nt,'EVEX')
        size=ins[end][0]+len(ins[end][1].split())-ins[start][0]
        results.append((nt,kind,len(body),size,lut,qload,dp,madd,fma,hints,hadd,len(stack),peak,union))
        for i,x in enumerate(ins):
            fmt=lambda v:' '.join(map(str,sorted(v)));trace.append((nt,kind,hex(x[0]),x[1],x[2]+' '+x[3],fmt(x[4]),fmt(x[5]),fmt(li[i]),fmt(lo[i]),max(len(li[i]),len(lo[i])),int(start<=i<=end)))
    assert sorted(x[0] for x in results)==[1,2,3,4,6],(file,results)
    print(file,'nt kind static tile-insns bytes LUT/5 qloads/5 dp/5 madd/5 FMA/5 hints/5 hadd stack peak union');print('\n'.join(' '.join(map(str,x)) for x in sorted(results)))
    with file.with_suffix('.nb5-liveness.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['nt','kind','addr','bytes','instruction','use','def','live_in','live_out','peak','tile']);w.writerows(trace)
