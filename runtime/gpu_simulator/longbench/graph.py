"""Build Qwen3 tensor dependencies and adapt launch geometry."""
from math import ceil

from .model import GEMMS, tile_from_symbol
from .tensor_dependencies import tensors


def graph(groups):
    producer={}
    previous_kv={}
    last_group={}
    nodes=[]
    edges=[]
    for f in groups:
        key=f['key']
        tag=f"{key}:{f['phase']}{f['step']}"
        parents=last_group.get(key)
        prior_layer_cache={k:v for k,v in previous_kv.items() if k[0]==key}
        ordered={}
        for original in f['nodes']:
            idx=len(nodes)
            raw=dict(original)
            layer=raw['layer']
            node=dict(raw,id=idx,local_id=raw['id'],frame=tag,m=f['m'],prefix=f['prefix'])
            role=raw['role']
            assert not role.startswith('unmapped/'), node
            old_phase='prefill' if f['phase']=='P' else 'decode2'
            x,y=tensors(old_phase,layer,role)
            def remap(name):
                if name.startswith(('input:','weight:')):
                    return name
                if name.startswith('decode1:'):
                    return previous_kv.get((key,layer),f'external_prefix:{key}:{layer}')
                return f'{tag}:{name.split(":",1)[1]}'
            reads=list(map(remap,x))
            writes=list(map(remap,y))
            if f['phase']=='P' and layer is not None and f['prefix']:
                cache=prior_layer_cache.get((key,layer),f'external_prefix:{key}:{layer}')
                if role=='kv_store':
                    reads.append(cache)
                if role=='prefill_attention':
                    reads.append(cache)
            node.update(reads=reads,writes=writes)
            if raw['stream'] in ordered:
                edges.append(dict(src=ordered[raw['stream']],dst=idx,kind='stream'))
            elif parents is not None:
                edges.append(dict(src=parents,dst=idx,kind='request_step'))
            ordered[raw['stream']]=idx
            for name in reads:
                if name in producer:
                    edges.append(dict(src=producer[name],dst=idx,kind='tensor',tensor=name))
            for name in writes:
                assert name not in producer,name
                producer[name]=idx
            if role=='kv_store':
                previous_kv[key,layer]=writes[0]
            nodes.append(node)
        last_group[key]=nodes[-1]['id']
    return dict(kind='profile scopes, request-local kernel instances',nodes=nodes,edges=edges)


def identity(n):
    return n['role'],n['kind'],n['kernel'],n['symbol'],tuple(n['grid']),tuple(n['block']),n['registers'],n['smem'],n.get('bytes',0),n.get('parallel_splits',0)


def workload_plan(node,m):
    n=dict(node,grid=list(node['grid']))
    role=n['role']
    if role in GEMMS and role!='logits':
        nn,_=GEMMS[role]
        tm,tn,_,_=tile_from_symbol(n['kernel'],role)
        n['grid']=[ceil(nn/tn),ceil(m/tm),n['grid'][2]]
    elif role=='embedding':
        n['grid']=[m,2,1]
    elif role in ('norm1','norm2','final_norm','kv_store'):
        n['grid']=[ceil(m/2),1,1]
    elif role in ('qknorm','rope'):
        n['grid']=[min(1728,5*m),1,1]
    elif role in ('kv_pack_k','kv_pack_v'):
        n['grid']=[2*m,1,1]
    elif role=='activation':
        n['grid']=[6*m,1,1]
    elif role=='prefill_attention':
        n['grid']=[1,32,ceil(m/128)]
    elif role=='splitk_init':
        # Archived launches use one int semaphore per output tile.
        n['bytes']=4*ceil(m/256)*32
    return n
