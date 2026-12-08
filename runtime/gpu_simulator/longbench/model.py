"""Finite-resource tile schedules. Work units are bytes, warp instructions or FLOPs."""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from heapq import heapify, heapreplace
from math import ceil, prod, sqrt
import re

from ..references import PREV, SOFT, load

VARIANTS=('aggregate','dependencies','address_traffic','sass_attention')
HIDDEN, KV_HEADS, HEADS, D, FFN, VOCAB=4096,8,32,128,12288,151936
HW=load(SOFT/'prediction_contract.json')['hardware']['trace']
PIPE=load(SOFT/'probe/parameters.json')['primitive']
GEMMS={'qkv':(6144,HIDDEN),'oproj':(HIDDEN,HIDDEN),'gate_up':(2*FFN,HIDDEN),
       'down':(HIDDEN,FFN),'logits':(VOCAB,HIDDEN)}
EVIDENCE=load(PREV/'operator_evidence.json')['sass_loops']
RATES={'scalar':HW['scalar_instructions'],'sfu':HW['sfu_results'],
       'issue':HW['warp_issue'],'smem':HW['shared_bw'],'tensor':HW['tensor_flops'],
       'barrier':HW['barrier_threads']}


@dataclass(frozen=True)
class Event:
    name: str
    parent: tuple
    resource: str
    amount: float
    fixed_cycles: float=0.0


class Program:
    def __init__(self):
        self.events=[]

    def add(self,name,resource,amount,parents=(),cycles=0):
        if isinstance(parents,str):
            parents=(parents,)
        assert all(any(n.name==p for n in self.events) for p in parents), (name,parents)
        assert all(x.name!=name for x in self.events)
        self.events.append(Event(name,parents,resource,amount,cycles))
        return name

    def __repr__(self):
        return str(self.events)


def resource_cycles(event):
    if event.resource=='ld':
        return event.fixed_cycles+event.amount/128
    if event.resource=='st':
        return event.fixed_cycles+event.amount/128
    if event.resource=='shuffle':
        return event.fixed_cycles+event.amount/HW['warp_issue']
    if event.resource=='agu':
        return event.fixed_cycles+event.amount/HW['warp_issue']
    return event.fixed_cycles+event.amount/RATES.get(event.resource,1)


def critical(program, simplified=False, *, compute_only=False, through=None):
    ended={}
    ports={}
    for event in program.events:
        cycles=resource_cycles(event)
        start=max((ended[p] for p in event.parent),default=0)
        port=event.resource
        if compute_only and port in ('ld','st'):
            ended[event.name]=start
            continue
        if simplified:
            if port in ('ld','st'):
                cycles=0
            elif port in ('shuffle','barrier','smem','agu'):
                cycles=event.amount/RATES.get(port,HW['warp_issue'])
        # Separate shared/ALU/SFU/LD/ST resources. Structural hazards serialize.
        start=max(start,ports.get(port,0))
        ended[event.name]=start+cycles
        ports[port]=start+max(0,cycles-event.fixed_cycles)
        if event.name == through:
            return ended[event.name]
    return max(ended.values(),default=0)


def sm_slots(n):
    threads=prod(n['block'])
    warps=ceil(threads/32)
    regs=ceil(n['registers']*32/256)*256*warps
    shared=ceil(n['smem']/256)*256
    return min(HW['max_ctas_sm'],HW['max_warps_sm']//warps,
               HW['regs_sm']//regs if regs else HW['max_ctas_sm'],
               HW['smem_sm']//shared if shared else HW['max_ctas_sm'])


def cyclic_wave(blocks,cycles,n):
    resident=sm_slots(n)
    count=min(blocks,HW['sms'])
    waves=ceil(blocks/HW['sms'])
    # Warp work shares SM ports. Residency hides only the latency component.
    return cycles*waves, resident, count


def rolling(values):
    sm=[0.0]*HW['sms']
    heapify(sm)
    for count,value in values:
        for _ in range(count):
            heapreplace(sm,sm[0]+value)
    return max(sm)


def memory(read,write,miss,variant):
    # GB/s is numerically B/ns. Distinct return and DRAM transfer paths overlap.
    dram=(miss+max(0,write-HW['effective_l2_bytes']))/HW['hbm_bw']
    return max((read+write)/HW['l2_bw'],dram)


def tile_from_symbol(name,role):
    if name=='Kernel2':
        return 64,64,64,6
    m=re.search(r'bf16_(\d+)x(\d+).*_stages_(\d+)x(\d+)_tn',name)
    if not m:
        raise ValueError((name,role))
    tn,tm,tk,stages=map(int,m.groups())
    return tm,tn,tk,stages


def dense(n,m,role,variant,*,compute_only=False):
    if role=='logits':
        m=1
    nn,k=GEMMS[role]
    tm,tn,tk,slots=tile_from_symbol(n['kernel'],role)
    grid=n['grid']
    split=grid[2]
    panels=ceil(k/(tk*split))
    blocks=prod(grid)
    threads=prod(n['block'])
    warps=ceil(threads/32)
    static=EVIDENCE.get(n['kernel'])
    # SASS counters verify data-flow resource visits, while full tile MMA counts
    # include padded rows and columns. Source K slicing supplies panel count.
    if static:
        op=static['opcodes']
        hmma=op['HMMA']
        ldm=op['LDSM']
        inst=static['static_site_count']
    else:
        hmma=ceil((tm*tn*tk)/(warps*16*8*16))
        ldm=ceil((tm+tn)*tk*2/(warps*512))
        inst=hmma+ldm+ceil((tm+tn)*tk*2/(threads*16))+warps
    tile_a=min(tm,m)*tk*2
    tile_b=tn*tk*2
    dot=hmma*warps*2*16*8*16
    p=Program()
    a=p.add('load_a_lane_vectors','ld',tile_a,cycles=HW['l2_lookup_ns']*HW['sm_mhz']/1000)
    b=p.add('load_b_lane_vectors','ld',tile_b,cycles=HW['l2_lookup_ns']*HW['sm_mhz']/1000)
    stash=p.add('copy_to_shared','smem',tile_a+tile_b,(a,b))
    wait=p.add('async_group_ready','barrier',threads,stash)
    ld=p.add('first_operand_ldmatrix_group','smem',ldm*warps*512/4,wait,29.125)
    p.add('mma_issue','tensor',dot,ld,24)
    p.add('remaining_ldmatrix','smem',ldm*warps*512*3/4,wait)
    p.add('address_and_scoreboard','issue',inst*warps,wait)
    p.add('write_partial_or_final','st',min(tm,m)*tn*2,('mma_issue','remaining_ldmatrix'),19)
    if split>1 and not n.get('parallel_splits'):
        p.add('prior_split_semaphore','barrier',threads,'mma_issue')
        p.add('partial_accumulator_read_add_store','scalar',min(tm,m)*tn*2,'prior_split_semaphore')
    l2cycle=HW['l2_lookup_ns']*HW['sm_mhz']/1000
    smem=(tile_a+tile_b+ldm*warps*512)/128
    arithmetic=max(dot/HW['tensor_flops'],inst*warps/HW['warp_issue'])
    if compute_only:
        panel=max(arithmetic+29.125,smem,threads/HW['barrier_threads'])
    elif variant=='aggregate':
        panel=threads/HW['barrier_threads']+smem/4+max(arithmetic,smem*3/4)
    else:
        # An async-loaded operand panel can overlap the preceding MMA. The first
        # LDSM result gates MMA; all remaining shared work competes for one port.
        panel=max(arithmetic+29.125,smem,threads/HW['barrier_threads']+
                  (l2cycle+(tile_a+tile_b)/128)/max(1,slots-1))
    # Reuse within a dispatch wave of CTAs before replacing the window from HBM.
    logical=m*k*2*ceil(nn/tn)+nn*k*2*ceil(m/tm)
    output=m*nn*(4 if n.get('parallel_splits') else 2)*split
    activation=m*k*2
    waves=ceil(blocks/HW['sms'])
    ns=panel*panels*waves*1000/HW['sm_mhz']
    if split>1 and not n.get('parallel_splits'):
        ns+=waves*(threads/HW['barrier_threads']+ceil(min(tm,m)*tn/64))*1000/HW['sm_mhz']
    if compute_only:
        return p,ns,activation+nn*k*2,output
    if m==1:
        weight_reads=nn*k*2
    elif variant in ('aggregate','dependencies'):
        weight_reads=nn*k*2*min(ceil(m/tm),ceil(blocks/(108*sm_slots(n))))
    else:
        # CUBLAS TN ordering advances grid X through columns. For each active
        # working window, stream a slice of K for all M tiles and retain B panels.
        live=min(blocks,108*sm_slots(n))
        mtiles=ceil(m/tm)
        nt=ceil(nn/tn)
        height=max(1,ceil(live/nt))
        depth=ceil(HW['effective_l2_bytes']/max(1,(live*tile_b+height*tile_a)))
        weight_reads=nn*k*2*max(1,ceil(mtiles/max(1,height*depth)))
    if m==1 and variant!='aggregate':
        # Enough independent memory instructions must keep an SM in flight.
        # Bound transfer by payload per active SM, warps, and cp.async groups.
        effective_credits=warps*max(1,slots-1)*(tile_a+tile_b)
        rtt=HW['l2_lookup_ns']+HW['hbm_extra_ns']
        credit_floor=weight_reads/(min(108,blocks)*effective_credits/rtt)
    else:
        credit_floor=0
    ns+=2*HW['l2_lookup_ns']+(output/blocks)/128*waves*1000/HW['sm_mhz']
    return p,max(ns,memory(logical,output,weight_reads+activation,variant),credit_floor),logical,output


def attention(n,m,prefix,role,variant,sass):
    p=Program()
    if role=='decode_attention_reduce':
        contexts=prefix+1
        splits=max(1,min(8,ceil(contexts/32)))
        p.add('partial_lse_ld','ld',4*splits,cycles=HW['l2_lookup_ns']*HW['sm_mhz']/1000)
        p.add('split_max','shuffle',splits,'partial_lse_ld',24)
        p.add('partial_vector_ld','ld',4*D*splits,cycles=HW['l2_lookup_ns']*HW['sm_mhz']/1000)
        p.add('stable_exp','sfu',splits,'split_max',17.625)
        p.add('weighted_accumulate','scalar',2*D*splits,('stable_exp','partial_vector_ld'))
        p.add('divide_by_sum','sfu',D,'weighted_accumulate',24)
        p.add('bf16_out','st',D*2,'divide_by_sum',19)
        time=critical(p,variant=='aggregate')*1000/HW['sm_mhz']
        if variant=='sass_attention':
            time=sass('stage2',splits)
        return p,time,HEADS*splits*(D+1)*4,HEADS*D*2

    prefill=role=='prefill_attention'
    q,k=(128,128) if prefill else (16,32)
    warmer=HW['l2_lookup_ns']*HW['sm_mhz']/1000
    x=p.add('k_tiles_gmem','ld',k*D*2,cycles=warmer)
    v=p.add('v_tiles_gmem','ld',k*D*2,cycles=warmer)
    layout=p.add('pack_k_smem','smem',k*D*2,x)
    qk=p.add('qk_mma','tensor',2*q*k*D,layout)
    r=p.add('online_row_max','shuffle',q*k,qk,24)
    s=p.add('online_exp','sfu',q*k,r,17.625)
    p.add('store_prob_smem','smem',q*k*2,s)
    bar=p.add('probability_ready','barrier',prod(n['block']),'store_prob_smem')
    ld=p.add('load_prob_fragments','smem',q*k*2,bar,29.125)
    pv=p.add('pv_mma','tensor',2*q*k*D,(v,ld),24)
    p.add('commit_output_accumulator','scalar',2*q*D,pv)
    if prefill:
        qtiles=ceil(m/q)
        counts=[(HEADS,j) for j in range(1,qtiles+1)]
        pref_panels=ceil(prefix/k)
        pairs=pref_panels*qtiles+qtiles*(qtiles+1)//2
        read=HEADS*pairs*k*D*4+m*HEADS*D*2
        unique=(prefix+m)*KV_HEADS*D*4
        write=m*HEADS*D*2
        if variant=='sass_attention':
            placement=rolling((num,sass('prefill',count,pref_panels)) for num,count in counts)
        else:
            loop=critical(p,variant=='aggregate')*1000/HW['sm_mhz']
            placement=rolling((num,(count+pref_panels)*loop+2*HW['l2_lookup_ns'])
                              for num,count in counts)
        result=max(placement,memory(read,write,unique,variant))
    else:
        live=prefix+1
        group=n['grid'][1]
        splits=n['grid'][2]
        chunk=ceil(ceil(live/splits)/32)*32
        counts=[max(0,min(chunk,live-i*chunk)) for i in range(splits)]
        read=live*KV_HEADS*D*4+HEADS*D*2*splits
        write=HEADS*splits*(D+1)*4
        max_steps=max(ceil(n/k) for n in counts)
        if variant=='sass_attention':
            placement=sass('stage1',max_steps)
        else:
            placement=critical(p,variant=='aggregate')*max_steps*1000/HW['sm_mhz']
        # One first-miss read of K/V, shared across the grouped query heads.
        result=max(placement,memory(read,write,live*KV_HEADS*D*4,variant))
    return p,result,read,write


def normal(p,n,m):
    fused='FusedAdd' in n['kernel'] or 'fused_add' in n['kernel']
    blocks=prod(n['grid'])
    rows=ceil(m/blocks)
    vals=rows*HIDDEN
    threads=prod(n['block'])
    per_row=threads//rows
    latency=HW['l2_lookup_ns']*HW['sm_mhz']/1000
    p.add('input_vector_async_load','ld',vals*2,cycles=latency)
    p.add('scale_vector_load','ld',vals*2,cycles=latency)
    keep='input_vector_async_load'
    inputs=1
    if fused:
        p.add('residual_vector_async_load','ld',vals*2,cycles=latency)
        p.add('add_residual','scalar',vals,(keep,'residual_vector_async_load'))
        p.add('write_updated_residual','st',vals*2,'add_residual',19)
        keep='add_residual'
        inputs+=1
    p.add('square_and_lane_sum','scalar',2*vals,keep)
    keep='square_and_lane_sum'
    for level in range(5):
        keep=p.add(f'warp_tree_{level}','shuffle',ceil(threads/32),keep,PIPE['shuffle_chain']['result_cycles'])
        keep=p.add(f'add_level_{level}','scalar',threads,keep)
    groups=max(1,per_row//32)
    if groups>1:
        p.add('shared_partials_store','smem',groups*rows*4,keep,19)
        p.add('cta_reduce_visibility','barrier',threads,'shared_partials_store',23.5)
        keep=p.add('shared_partial_results','smem',groups*rows*4,'cta_reduce_visibility',23)
    p.add('reciprocal_sqrt','sfu',rows,keep,17.625)
    p.add('scale_and_cast','scalar',2*vals,('reciprocal_sqrt',keep,'scale_vector_load'))
    p.add('write_normalized','st',vals*2,'scale_and_cast',19)
    return m*HIDDEN*2*(inputs+1),m*HIDDEN*2*inputs


def elementwise(n,m,role,variant,*,compute_only=False):
    p=Program()
    grid=prod(n['grid'])
    threads=prod(n['block'])
    warps=ceil(threads/32)
    l2=HW['l2_lookup_ns']*HW['sm_mhz']/1000
    p.add('launch_tile_address','agu',warps,cycles=4)
    head_work=m*(HEADS+KV_HEADS)*D
    if role in ('norm1','norm2','final_norm'):
        read,write=normal(p,n,m)
    elif role=='qknorm':
        p.add('two_head_vectors_per_warp','ld',ceil(head_work/grid)*2,'launch_tile_address',l2)
        p.add('scale_weights','ld',ceil(head_work/grid)*2,'launch_tile_address',l2)
        keep=p.add('lane_accumulate_sq','scalar',2*ceil(head_work/grid),'two_head_vectors_per_warp')
        for step in range(4):
            sh=p.add(f'halfwarp_shuffle_{step}','shuffle',warps,keep,24)
            keep=p.add(f'halfwarp_sum_{step}','scalar',threads,sh)
        p.add('head_rsqrt','sfu',min(2*warps,ceil(m*40/grid)),keep,17.625)
        p.add('normalize_scale','scalar',2*ceil(head_work/grid),('head_rsqrt','scale_weights'))
        p.add('write_q_k_in_place','st',ceil(head_work/grid)*2,'normalize_scale',19)
        read,write=head_work*4,head_work*2
    elif role=='rope':
        p.add('token_position_load','ld',32,'launch_tile_address',l2)
        p.add('position_to_cos_sin_address','agu',warps,'token_position_load',4)
        p.add('cos_sin_vectors','ld',4*ceil(head_work/grid),'position_to_cos_sin_address',l2)
        p.add('q_k_head_vectors','ld',2*ceil(head_work/grid),'launch_tile_address',l2)
        p.add('rotate_paired_coordinates','scalar',3*ceil(head_work/grid),('cos_sin_vectors','q_k_head_vectors'))
        p.add('write_rotated_head','st',2*ceil(head_work/grid),'rotate_paired_coordinates',19)
        read,write=head_work*6+m*8,head_work*2
    elif role=='kv_store':
        count=ceil(m*2*KV_HEADS*D*2/grid)
        p.add('kv_slot_index_load','ld',32,'launch_tile_address',l2)
        p.add('k_vector_payload','ld',count/2,'launch_tile_address',l2)
        p.add('v_vector_payload','ld',count/2,'launch_tile_address',l2)
        p.add('paged_destination_address','agu',warps,'kv_slot_index_load',4)
        p.add('publish_key_and_value','st',count,('paged_destination_address','k_vector_payload','v_vector_payload'),19)
        write=m*KV_HEADS*D*4
        read=write+8*m
    elif role in ('kv_pack_k','kv_pack_v'):
        read=write=m*KV_HEADS*D*2
        p.add('strided_source_address','agu',warps*ceil(read/(16*threads*grid)),'launch_tile_address',8)
        p.add('strided_bf16_tensor_load','ld',ceil(read/grid),'strided_source_address',l2)
        p.add('contiguous_bf16_store','st',ceil(write/grid),'strided_bf16_tensor_load',19)
    elif role=='activation':
        read,write=m*FFN*4,m*FFN*2
        count=ceil(m*FFN/grid)
        p.add('gate_load','ld',count*2,'launch_tile_address',l2)
        p.add('up_load','ld',count*2,'launch_tile_address',l2)
        p.add('negate_gate','scalar',count,'gate_load')
        p.add('silu_exp','sfu',count,'negate_gate',17.625)
        p.add('add_one','scalar',count,'silu_exp',4)
        p.add('reciprocal','sfu',count,'add_one',17.625)
        p.add('multiply_gate_and_up','scalar',2*count,('reciprocal','up_load'))
        p.add('write_silu_multiply','st',count*2,'multiply_gate_and_up',19)
    elif role in ('embedding','logit_gather'):
        copies=m if role=='embedding' else 1
        read,write=copies*(HIDDEN*2+8),copies*HIDDEN*2
        p.add('index_vector','ld',32,'launch_tile_address',l2)
        p.add('indexed_row_address','agu',warps,'index_vector',4)
        p.add('gather_vector','ld',ceil(read/grid),'indexed_row_address',l2)
        p.add('copy_vector_to_consumer','st',ceil(write/grid),'gather_vector',19)
    elif role in ('gate_splitk_init','splitk_init','infrastructure_memset') or n['kind']=='MEMSET':
        size=n.get('bytes',1024)
        p.add('zero_fill_transactions','st',size,cycles=8)
        read,write=0,size
    elif role.startswith('splitk_reduce:'):
        base_role=role.split(':')[1]
        cols,_=GEMMS[base_role]
        splits=n['parallel_splits']
        read=m*cols*4*splits
        write=m*cols*2
        prev='launch_tile_address'
        for i in range(splits):
            buf=p.add(f'partial_{i}_vector','ld',ceil(read/(splits*grid)),'launch_tile_address',l2)
            prev=p.add(f'partial_{i}_accumulate','scalar',ceil(m*cols/grid),(buf,prev))
        cast=p.add('convert_fp32_to_bf16','scalar',ceil(m*cols/grid),prev,4)
        p.add('publish_final_c','st',ceil(write/grid),cast,19)
    elif role in ('logit_cast','logit_softcap'):
        read=VOCAB*(2 if role=='logit_cast' else 4)
        write=VOCAB*4
        p.add('vocab_vector_load','ld',ceil(read/grid),'launch_tile_address',l2)
        keep='vocab_vector_load'
        if role=='logit_softcap':
            p.add('tanh_exp','sfu',ceil(VOCAB/grid),keep,17.625)
            keep=p.add('ratio_and_scale','scalar',4*ceil(VOCAB/grid),'tanh_exp')
        p.add('fp32_vectors','st',ceil(write/grid),keep,19)
    elif role in ('logit_scan_init','logit_scan','logit_select_index','logit_meta'):
        count=1
        read=0 if role=='logit_scan_init' else 8*count
        write=8*count
        keep='launch_tile_address'
        if read:
            keep=p.add('metadata_load','ld',32,keep,l2)
        if role=='logit_scan':
            keep=p.add('warp_prefix_scan','shuffle',warps,keep,24)
            keep=p.add('publish_cta_scan','smem',warps*4,keep,19)
            keep=p.add('block_prefix_ready','barrier',threads,keep,23.5)
        p.add('metadata_store','st',32,keep,19)
    elif n['kind']=='MEMCPY':
        read=write=n['bytes']
        p.add('transfer_from_source','ld',read,'launch_tile_address',l2)
        p.add('transfer_destination','st',write,'transfer_from_source',19)
    else:
        raise KeyError((role,n['kernel'],n['symbol']))
    simplified=variant=='aggregate'
    cycles=critical(p,simplified,compute_only=compute_only)
    if n['kind']=='KERNEL':
        waves=ceil(grid/HW['sms'])
        r=sm_slots(n)
    else:
        waves,r=1,1
    pressure=Counter()
    for ev in p.events:
        if compute_only and ev.resource in ('ld','st'):
            continue
        pressure[ev.resource]+=resource_cycles(ev)-ev.fixed_cycles
    steady=max(max(pressure.values(),default=0),cycles/r)
    elapsed=(cycles+(waves-1)*steady)*1000/HW['sm_mhz']
    if compute_only:
        return p,elapsed,read,write
    if simplified:
        miss=read if read>HW['effective_l2_bytes'] else 0
    elif variant=='dependencies':
        miss=max(0,read-HW['effective_l2_bytes'])
    else:
        # Coalesced physical 32B sectors; V and K have a 6144-element source stride.
        if role in ('kv_pack_k','kv_pack_v') and not m%2==0:
            read+=32
        miss=max(0,max(read,write)-HW['effective_l2_bytes'])
    return p,max(elapsed,memory(read,write,miss,variant)),read,write


def predict_node(n,m,prefix,variant,sass,eager_boundary_ns=0):
    role=n['role']
    if role in GEMMS:
        result=dense(n,m,role,variant)
    elif role in {'prefill_attention','decode_attention_tiles','decode_attention_reduce'}:
        result=attention(n,m,prefix,role,variant,sass)
    else:
        result=elementwise(n,m,role,variant)
    p,ns,read,write=result
    # Independent empty-node measurement accounts for runtime/kernel dispatch
    # inside CUPTI activity; this is single-node, never a per-graph launch.
    return p,ns+(eager_boundary_ns if variant!='aggregate' else 0),read,write
