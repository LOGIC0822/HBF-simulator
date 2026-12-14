"""Inputs and independent address oracles. Nothing here selects backend behavior."""
from math import ceil
import json
import numpy as np

from v5ir.checker import Bound, Buffer
from v5ir.ir import require
from v5ir.triton import convert


def compiled(root, sample):
    name = sample["name"]
    dims = sample["dims"]
    m,n = dims[:2]
    if len(dims)==2:
        counts = dict(X=m*n, W=n, Y=m*n)
        b = dict(N=n)
    else:
        k = dims[2]
        counts = dict(A=m*k,B=k*n,C=m*n)
        b = dict(M=m,N=n,K=k)
    for var,addr in zip(counts,sample["addresses"]):
        b[var] = Buffer(addr,counts[var])
    return Bound(convert(root/(name+".ttir")), sample["grid"], b)


def attention(root, kernel, length, splits=8, prefix=0, reverse=False):
    files = list((root/"gpu/triton").glob("*/"+kernel+".ttir"))
    require(len(files)==1, "ambiguous attention implementation")
    ir = convert(files[0])
    # One sequence, BF16 Q/O [T,32,128], K/V [T,8,128]. Runtime indices
    # are controlled bindings; graph capture does not preserve KV contents.
    b = dict(kv_group_num=4, sm_scale=.088388, k_scale=1., v_scale=1., sm_scale_withk=.088388,
             stride_mid_ob=32*8*128, stride_mid_oh=8*128, stride_mid_os=128)
    for name in ("q","o","k","v","buf_k","buf_v"):
        b["stride_"+name+"bs"] = 4096 if name in ("q","o") else 1024
        b["stride_"+name+"h"] = 128
    pre = kernel=="_fwd_kernel"
    count = prefix if pre else length
    require(1<=splits<=8 and length>0 and prefix>=0, "attention arguments")
    order = list(range(max(count,1)))
    if reverse:
        order.reverse()
    arrays = dict(kv_indptr=[0,count],qo_indptr=[0,length],kv_indices=order,num_kv_splits=[splits])
    for i,(key,data) in enumerate(arrays.items(),1):
        b[key] = Buffer(i<<30,len(data),data)
    for i,(key,size) in enumerate(dict(Q_Extend=length*4096,O_Extend=length*4096,
                                      K_Extend=length*1024,V_Extend=length*1024,
                                      K_Buffer=len(order)*1024,V_Buffer=len(order)*1024,
                                      Q=4096,O=4096).items(),10):
        b[key] = Buffer(i<<30,size)
    b["Att_Out"] = b["Mid_O"] = Buffer(20<<30,32*8*128,allocation="partial")
    b["Att_Lse"] = b["Mid_O_1"] = Buffer(21<<30,32*8,allocation="lse")
    grid = [1,32,ceil(length/128)] if pre else ([1,8,8] if kernel.endswith("stage1") else [1,32,1])
    return Bound(ir,grid,b)


def offsets(events,key):
    arrays = [e.offsets for e in events if e.tensor==key]
    return np.sort(np.concatenate(arrays)) if arrays else np.array([],dtype=int)


def verify(events,key,expected):
    # Sorting retains multiplicity. Sequence checks are performed separately per iteration.
    actual = offsets(events,key)
    expected = np.sort(np.asarray(expected).reshape(-1))
    require(np.array_equal(actual,expected), f"{key} mismatched addresses: {len(actual)}/{len(expected)}")


def rows(tokens,head,stride):
    return np.asarray(list(tokens))[:,None]*stride+head*128+np.arange(128)


def check_prefill(events, pid, length, prefix, reverse):
    _,h,z = pid
    q = range(z*128,min(length,(z+1)*128))
    kv = range(min(length,(z+1)*128))
    for key in ("Q_Extend","O_Extend"):
        verify(events,key,rows(q,h,4096))
    for key in ("K","V"):
        verify(events,key+"_Extend",rows(kv,h//4,1024))
        verify(events,key+"_Buffer",rows(range(prefix),h//4,1024))
        for e in events:
            if e.tensor in (key+"_Buffer",key+"_Extend"):
                i = e.iteration[-1]
                ids = range(i,min(prefix if e.tensor.endswith("Buffer") else len(kv),i+128))
                if reverse and e.tensor.endswith("Buffer"):
                    ids = [prefix-1-j for j in ids]
                verify([e],e.tensor,rows(ids,h//4,1024))
    verify(events,"kv_indices",range(prefix))
    tiles = ceil(prefix/128)+ceil(len(kv)/128)
    require(sum(e.work for e in events if e.kind=="MATMUL")==tiles*4*128**3,"QK/PV work")
    require(sum(e.kind=="REDUCE" for e in events)==tiles*2,"online reductions")


def span(length,splits):
    return 32*ceil(length/(splits*32))


def check_split(events,pid,length,splits,reverse):
    _,h,z = pid
    width = span(length,splits)
    ids = range(width*z,min(width*(z+1),length))
    verify(events,"kv_indices",ids)
    tokens = [length-1-i for i in ids] if reverse else ids
    for key in ("K_Buffer","V_Buffer"):
        verify(events,key,rows(tokens,h,1024))
        for e in events:
            if e.tensor==key:
                i = e.iteration[-1]
                ids_part = range(i,min(i+32,length))
                if reverse:
                    ids_part = [length-1-j for j in ids_part]
                verify([e],key,rows(ids_part,h,1024))
    heads = np.arange(h*4,h*4+4) if ids else np.array([],dtype=int)
    verify(events,"Q",heads[:,None]*128+np.arange(128))
    verify(events,"Att_Lse",heads*8+z)
    verify(events,"Att_Out",(heads[:,None]*8+z)*128+np.arange(128))
    require(sum(e.work for e in events if e.kind=="MATMUL")==ceil(len(ids)/32)*4*16*32*128,
            "padded grouped dot work")


def check_reduce(events, pid, length, splits):
    h = pid[1]
    ids = h*8+np.arange(ceil(length/span(length,splits)))
    verify(events,"Mid_O_1",ids)
    verify(events,"Mid_O",ids[:,None]*128+np.arange(128))
    verify(events,"O",h*128+np.arange(128))
