"""Audit the serialized stack independently of the model builder.

Usage: python3 -B tests/v5ir/verify_stack.py <suite directory> <A100 root>
        <frontend audit/launches.csv> <counter comparisons/operators.csv>
"""
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

from verify_session import inspect, rows, save


def covers(spans,start,stop,unique=False):
    cursor=start
    for a,b in sorted(spans):
        assert start<=a<b<=stop and a<=cursor and (not unique or a==cursor)
        cursor=max(b,cursor)
    assert cursor==stop


def binding_audit(meta,cfg):
    """Validate each producer-consumer edge against distinct physical allocations."""
    count,n=cfg['layers'],cfg['tokens']
    objects=meta["allocations"]
    launches=meta["launches"]
    assert len(launches)==count*(13+12*cfg['decode_steps'])
    seen=set()
    end=0
    for key,obj in sorted(objects.items(),key=lambda kv:kv[1]['base']):
        assert key==obj['allocation'] and obj['base']>=end and obj['id'] not in seen
        end=obj['base']+obj['width']*obj['count']
        seen.add(obj['id'])
    groups=defaultdict(dict)
    for m in launches:
        step,j,role=m['step'],m['layer'],m['role']
        group=groups[step,j]
        assert role not in group and m['phase']==('decode' if step else 'prefill')
        for name,address,size,ver in m['views'].values():
            item=objects[name]
            assert address>=item['base'] and ver==item['version']
            assert 0<size and address+size<=item['base']+item['count']*item['width']
        group[role]=m['views']
    assert list(groups)==[(step,j) for step in range(1+cfg['decode_steps']) for j in range(count)]
    weights=set()
    kv=set()
    remote=set()
    for (i,j),v in groups.items():
        assert len(v)==(12 if i else 13)
        def same(a,b):
            assert a==b,(i,j,a,b)
        # Distinct external input only at the start of each pass.
        first=v['norm1']
        if j==0:
            assert objects[first['X'][0]]['external'] and 'R' not in first
            same(first['X'],v['norm2']['R'])
        else:
            prev=groups[i,j-1]
            same(first['X'],prev['down']['C'])
            same(first['R'],prev['norm2']['S'])
            same(first['S'],v['norm2']['R'])
            assert first['X']!=first['R'] and not objects[first['X'][0]]['external']
        for a,b in [(first['Y'],v['qkv']['A']),(v['oproj']['C'],v['norm2']['X']),
                    (v['norm2']['Y'],v['gate_up']['A']),(v['gate_up']['C'],v['activation']['G']),
                    (v['activation']['Y'],v['down']['A']),(v['qkv']['C'],v['qknorm']['X']),
                    (v['qknorm']['Y'],v['rope']['X']),(v['rope']['K'],v['kv_store']['K']),
                    (v['qkv']['C'],v['kv_store']['V'])]:
            same(a,b)
        if meta['schema']=='v5-worker-6':
            # The two physical views span the pitched rows, including holes.
            tokens=1 if i else n
            obj,base,size,version=v['qkv']['C']
            assert size==tokens*12288
            same(v['qknorm']['Y'],v['qkv']['C'])
            same(v['rope']['Q'],[obj,base,size-4096,version])
            same(v['rope']['K'],[obj,base+8192,size-10240,version])
            same(v['rope']['Q'],v['decode_attention_tiles']['Q'] if i else v['prefill_attention']['Q_Extend'])
            same(v['norm2']['X'],v['norm2']['Y'])
            if j:
                same(first['X'],first['Y'])
                same(first['R'],first['S'])
                same(v['norm2']['R'],v['norm2']['S'])
        for role in ('qkv','gate_up','oproj','down','norm1','norm2','qknorm'):
            arg='B' if 'B' in v[role] else 'W'
            w=v[role][arg]
            same(w,groups[0,j][role][arg])
            assert objects[w[0]]['external']
            assert objects[w[0]]['placement']==(cfg['route'] if role==cfg['target'] else 'local')
            weights.add(w[0])
            if role==cfg['target'] and cfg['route']!='local':
                remote.add(w[0])
        for key in ('K','V'):
            dst=v['kv_store'][key+'B']
            same(dst,groups[0,j]['kv_store'][key+'B'])
            assert not objects[dst[0]]['external'] and objects[dst[0]]['placement']=='local'
            kv.add(dst[0])
            if i:
                src=v['decode_attention_tiles'][key+'_Buffer']
                same(src,[dst[0],dst[1],(n+i)*2048,dst[3]])
            else:
                same(v['prefill_attention'][key+'_Extend'],v['kv_pack_'+key.lower()]['Y'])
        if i:
            same(v['decode_attention_tiles']['Att_Out'],v['decode_attention_reduce']['Mid_O'])
            same(v['decode_attention_tiles']['Att_Lse'],v['decode_attention_reduce']['Mid_O_1'])
        same(v['oproj']['A'],v['decode_attention_reduce']['O'] if i else v['prefill_attention']['O_Extend'])
    assert len(weights)==count*7 and len(kv)==count*2
    assert remote=={k for k,x in objects.items() if x['placement']!='local'}
    return dict(weight_objects=len(weights),kv_objects=len(kv),remote_objects=len(remote),
                arena_end_B=end,residual_edges=2*(count-1)*(cfg['decode_steps']+1))


def check_plan(d,meta,cfg):
    """Stream the wire format, including unexecuted long-stack cases."""
    digest=sha256()
    with (d/'plan.txt').open('rb') as f:
        for buf in iter(lambda:f.read(1<<20),b''):
            digest.update(buf)
    assert digest.hexdigest()==meta['input_sha256']
    n=cfg['tokens']
    kv_intervals=0
    with (d/'plan.txt').open() as f:
        ver,route,num,logged=next(f).split()
        assert ver in ('v5-worker-4','v5-worker-5','v5-worker-6') and route==cfg['route'] and int(num)==cfg['kernels']
        ver_header=ver
        prefix,arena,*_=map(int,next(f).split())
        for _ in range(9):
            next(f)
        for m in meta['launches']:
            label,kind,slots,nt=next(f).split()
            assert label==m['kernel'] and kind==m['form'] and int(slots)==m['slots']
            ranges={}
            for _ in range(int(nt)):
                name,addr,width,no,access=next(f).split()
                obj,base,size,_=m['views'][name]
                decl=meta['allocations'][obj]
                assert (int(addr),int(width),int(no),int(access))==(base,size,decl['id'],int(not decl['external']))
                assert base+size<=arena and ((base+size<=prefix) if decl['placement']!='local' else (base>=prefix))
                ranges[name]=base,base+size
            assert len(ranges)==len(m['views'])
            tiles,depth,ops=map(int,next(f).split())
            assert tiles*depth==m['expected']['ctas'] and tiles*ops==m['expected']['events']
            high=[0,0,0]
            for _ in range(tiles):
                high=list(map(max,high,map(int,next(f).split())))
            role=m['role']
            windows=defaultdict(list)
            pitch_checks={
                ('rope','STORE','Q'):(0,8192), ('rope','STORE','K'):(0,2048),
                ('prefill_attention','LOAD','Q_Extend'):(0,8192),
                ('decode_attention_tiles','LOAD','Q'):(0,8192),
                ('kv_store','LOAD','K'):(0,2048), ('kv_store','LOAD','V'):(10240,2048),
                ('kv_pack_k','LOAD','X'):(0,2048), ('kv_pack_v','LOAD','X'):(10240,2048)}
            pitched=defaultdict(list)
            volume={'STORE':0,'LOAD':0}
            for ix in range(ops):
                z,op,name,ver,work,ndeps,parts,*deps=next(f).split()
                if kind=='variable' and parts=='0':
                    deps=deps[7:]
                assert len(deps)==int(ndeps) and all(0<=int(x)<ix for x in deps)
                if parts=='0':
                    continue
                delta=high['ABC'.index(name)] if kind=='regular' else 0
                lo,hi=ranges[name]
                for _ in range(int(parts)):
                    a,width,count,stride=map(int,next(f).split())
                    assert width>0 and count>0 and lo<=a and a+width+delta+(count-1)*stride<=hi
                    volume[op]+=width*count
                    if ver_header=='v5-worker-6' and (role,op,name) in pitch_checks:
                        offset,length=pitch_checks[role,op,name]
                        for t in range(count):
                            r,c=divmod(a+t*stride-lo,12288)
                            assert offset<=c and c+width<=offset+length
                            pitched[name].append((r*length+c-offset,r*length+c-offset+width))
                    if ((role=='kv_store' and op=='STORE' and name in ('KB','VB')) or
                        (role=='decode_attention_tiles' and name in ('K_Buffer','V_Buffer'))):
                        windows[name].extend((a+t*stride,a+t*stride+width) for t in range(count))
            for key,field in [('LOAD','read_B'),('STORE','write_B')]:
                assert volume[key]*tiles==m['expected'][field]
            step=m['step']
            if ver_header=='v5-worker-6':
                for (tag,_,key),(_,length) in pitch_checks.items():
                    if tag==role:
                        covers(pitched[key],0,(1 if step else n)*length,tag!='decode_attention_tiles')
            if role=='kv_store':
                for key in ('KB','VB'):
                    base=ranges[key][0]
                    a=base+((n+step-1)*2048 if step else 0)
                    covers(windows[key],a,base+(n+step)*2048,True)
                    kv_intervals+=1
            elif role=='decode_attention_tiles':
                for key in ('K_Buffer','V_Buffer'):
                    covers(windows[key],*ranges[key])
                    kv_intervals+=1
        assert not f.read().strip()
    return kv_intervals


def measured(history,archive,n,phase,step):
    # NSYS operator indices count kernels; MEMSET and MEMCPY are separate activities.
    snap=json.loads((archive/f't{n}/captured.json').read_text())
    nodes=[x for x in snap[phase][str(n)]['nodes'] if x['kind']=='KERNEL']
    points={}
    for rep in range(1,4):
        samples=history[n,phase,max(1,step),rep]
        assert len(samples)==len(nodes)
        for i,(row,x) in enumerate(zip(samples,nodes)):
            assert (int(row['index']),row['role'],row['kernel'])==(i,x['role'],x['kernel'])
            if x['layer'] is not None:
                key=x['layer'],x['role']
                points.setdefault(key,[]).append(int(row['ns'])/1e3)
    return points


def interval(case,cfg,stage,layer,sub,points):
    ms=[points[m['layer'],m['role']] for m,s in sub]
    assert all(len(v)==3 for v in ms)
    gold=median(sum(v) for v in zip(*ms))
    sim=sum(int(s['elapsed_fs']) for m,s in sub)/1e9
    delta=100*(sim/gold-1) if cfg['route']=='local' else ''
    wape=100*sum(abs(int(s['elapsed_fs'])/1e9-median(t)) for (m,s),t in zip(sub,ms))/sum(map(median,ms))
    return dict(case=case,tokens=cfg['tokens'],layers=cfg['layers'],route=cfg['route'],
                capacity_MiB=cfg['capacity_B']//(1<<20),phase='decode' if stage else 'prefill',
                step=stage,layer=layer,kernels=len(sub),sim_us=sim,
                a100_us=gold if delta!='' else '',signed_pct=delta,kernel_WAPE_pct=wape if delta!='' else '',
                **{k:sum(int(s[k]) for m,s in sub) for k in
                   ('read_B','write_B','hbm_read_B','hbm_write_B','hbf_submitted','hbf_read_B',
                    'replica_write_B','replica_read_B','lhb_read_B')})


def verify(root,archive,launches,counter_file):
    history=defaultdict(list)
    for s in rows(launches):
        history[int(s['tokens']),s['phase'],int(s['step']),int(s['repeat'])].append(s)
    counters={(int(t['cohort'][3:]),int(t['step']),t['role']):t for t in rows(counter_file)
              if t['cohort'].startswith('new') and t['layer']=='1'}
    checked=[]
    layers=[]
    phases=[]
    traffic=[]
    common=None
    for d in sorted(root.iterdir()):
        if not (d/'layer.json').exists():
            continue
        cfg=json.loads((d/'layer.json').read_text())
        meta=json.loads((d/'run.json').read_text())
        binds=binding_audit(meta,cfg)
        kv=check_plan(d,meta,cfg)
        executed=cfg['executed']
        if executed:
            entry=inspect(d)
        else:
            assert 'device_us' not in cfg and not (d/'summary.csv').exists()
            entry=dict(case=d.name,kernels=cfg['kernels'],events='',logged='',edges='',device_us='',worker_s='')
        checked.append(dict(**entry,executed=executed,wall_s=cfg['total_s'],**binds,kv_intervals=kv))
        print(d.name,checked[-1],flush=True)
        if not executed:
            continue
        n=cfg['tokens']
        route=cfg['route']
        results=rows(d/'summary.csv')
        if cfg['layers']==2 and n==512 and cfg['decode_steps']==2:
            with (d/'plan.txt').open('rb') as f:
                for _ in range(11):
                    next(f)
                body=sha256(f.read()).hexdigest()
            common=common or body
            assert body==common
        step_rows=rows(d/'by_step.csv')
        group_rows=rows(d/'by_layer.csv')
        for i in range(cfg['decode_steps']+1):
            phase='decode' if i else 'prefill'
            ref=measured(history,archive,n,phase,i)
            active=[(m,k) for m,k in zip(meta['launches'],results,strict=True) if m['step']==i]
            assert len(active)==cfg['layers']*(12 if i else 13)
            section=interval(d.name,cfg,i,'all',active,ref)
            phases.append(section)
            observed=step_rows[i]
            assert int(observed['end_fs'])-int(observed['start_fs'])==int(observed['drained_fs'])
            assert int(observed['elapsed_fs'])==round(section['sim_us']*1e9)
            assert int(observed['hbf_submitted'])==section['hbf_submitted']
            for j in range(cfg['layers']):
                sub=[(m,k) for m,k in active if m['layer']==j]
                row=interval(d.name,cfg,i,j,sub,ref)
                layers.append(row)
                window=group_rows[i*cfg['layers']+j]
                assert int(window['elapsed_fs'])==round(row['sim_us']*1e9)
                assert int(window['hbf_submitted'])==row['hbf_submitted']
                if route!='local':
                    for m,k in sub:
                        if m['role']!=cfg['target']:
                            assert int(k['hbf_submitted'])==0
                    enough=cfg['capacity_B']>=cfg['layers']*32*2**20
                    if not i:
                        assert row['hbf_submitted']==8192
                    elif enough:
                        assert row['hbf_submitted']==0
                    else:
                        assert row['hbf_submitted']>0
                else:
                    assert row['hbf_read_B']==row['hbf_submitted']==0
                if j==1 and cfg['layers']==2 and route=='local':
                    for m,k in sub:
                        key=n,i,m['role']
                        if key not in counters:
                            continue
                        ref_ctr=counters[key]
                        sig=m['resources']
                        assert (ref_ctr['grid'],ref_ctr['block'],int(ref_ctr['registers']),int(ref_ctr['read_repeats']))==(
                            'x'.join(map(str,sig['grid'])),'x'.join(map(str,sig['block'])),sig['registers'],3)
                        real=int(float(ref_ctr['a100_read_B']))
                        model=int(k['hbm_read_B'])
                        traffic.append(dict(tokens=n,phase=phase,step=i,layer_index=j,role=m['role'],
                                            a100_B=real,sim_B=model,delta_B=model-real,
                                            signed_pct=(model/real-1)*100 if real else ''))
    assert checked and phases
    save(root/'audit.csv',checked)
    save(root/'layers.csv',layers)
    save(root/'stages.csv',phases)
    if traffic:
        save(root/'layer1_hbm.csv',traffic)


if __name__=='__main__':
    verify(*(Path(k).resolve() for k in sys.argv[1:]))
