"""Reuse the event graph of verified, regular GEMM output tiles.

An x,y unit includes all z partitions of a serial Split-K implementation.
Only immutable topology and address expressions are shared. The existing
checker.replay creates fresh dependency, issue, and completion state per call.
"""
from dataclasses import dataclass, replace

import numpy as np

from . import tile_plan
from .trace_rules import load_plan
from .checker import Event
from .ir import require


@dataclass(frozen=True,slots=True)
class Rows:
    # Runs contain an element offset, row count and stride in elements.
    runs: tuple
    columns: int
    size: int

    @classmethod
    def compress(cls,offsets,columns):
        require(offsets.size and offsets.size%columns==0,"partial vector")
        matrix=offsets.reshape(-1,columns)
        first=matrix[:,0]
        require(np.array_equal(matrix,first[:,None]+np.arange(columns)),"irregular row")
        runs=[]
        i=0
        while i<len(first):
            stride=int(first[i+1]-first[i]) if i+1<len(first) else 0
            end=i+1
            while end<len(first) and int(first[end]-first[end-1])==stride:
                end+=1
            runs.append((int(first[i]),end-i,stride))
            i=end
        return cls(tuple(runs),columns,int(offsets.size))


@dataclass(frozen=True,slots=True)
class View:
    pattern: Rows
    shift: int

    @property
    def size(self):
        return self.pattern.size

    def __rmul__(self,width):
        # Used by Event.addresses only when individual lanes are requested.
        col=np.arange(self.pattern.columns,dtype=np.int64)
        return np.concatenate([(offset+self.shift+np.arange(count)[:,None]*stride+col).ravel()
                               for offset,count,stride in self.pattern.runs])*width


def spans(e):
    """Yield contiguous byte ranges in visit order without materializing lanes."""
    require(isinstance(e.offsets,View),"requires a compact memory event")
    v=e.offsets
    length=v.pattern.columns*e.width
    for start,count,stride in v.pattern.runs:
        base=e.buffer.base+(v.shift+start)*e.width
        for i in range(count):
            yield base+i*stride*e.width,length


class TileGraph:
    """Compile one representative tile. No shape-independent extrapolation."""
    def __init__(self,plan,launch,buffers):
        plan=load_plan(plan)
        self.bm,self.bn,bk=plan["tile"][:3]
        self.plan=plan
        self.digest=plan["digest"]
        self.shape=tuple(plan["shape"])
        self.gx,self.gy,_=launch["grid"]
        self.order=plan["kernel"]["source"]["order"]
        m,n,k=self.shape
        narrow=self.order=="grid_linear"
        require((m==1 or (narrow and m in (2,3,4) and m<=self.bm) or m==self.bm*self.gy) and
                (n==self.bn*(self.gx*self.gy if narrow else self.gx)),"nonuniform tail")
        bound=self.rebind(launch,buffers)
        first=self.reference(bound,(0,0))
        patterns={}
        self.code=[]
        for e in first:
            pattern=None
            delta=origin=0
            if e.tensor:
                stride=n if e.tensor=="C" else k
                cols=self.bn if e.tensor=="C" else bk
                origin=int(e.offsets[0])
                pattern=Rows.compress(e.offsets-origin,cols)
                pattern=patterns.setdefault(pattern,pattern)
                delta=e.buffer.version-buffers[e.tensor].version
                height=min(m,self.bm) if e.tensor!="B" else self.bn
                require(e.offsets.min()>=0 and e.offsets.max()<height*stride and
                        (e.tensor!="C" or (e.offsets%stride).max()<self.bn),
                        "reference outside the first tile")
            self.code.append((e.id,e.kind,frozenset(e.deps),e.iteration,e.line,e.work,e.tensor,
                              pattern,e.width,delta,origin,e.fn))
        self.code=tuple(self.code)
        self.unique_patterns=len(patterns)

    def rebind(self,launch,buffers):
        require(self.plan["digest"]==self.digest,"changed tile plan")
        return tile_plan.bind(self.plan,launch,self.shape,buffers)

    def reference(self,bound,xy):
        return tile_plan.events(self.plan,bound,xy)

    def events(self,bound,xy):
        require(bound.doc is self.plan["kernel"] and getattr(bound,"tile_digest",None)==self.digest
                and self.plan["digest"]==self.digest,
                "wrong binding")
        x,y=xy
        require(type(x) is type(y) is int and 0<=x<self.gx and 0<=y<self.gy,"invalid coordinate")
        m,n,k=self.shape
        i,j=tile_plan.coordinate(self.order,x,y,self.gx,self.gy)
        require(i*self.bm<m and j*self.bn<n,"tile bounds")
        shift={"A":i*self.bm*k,"B":j*self.bn*k,"C":i*self.bm*n+j*self.bn}
        versioned={}
        out=[]
        for idx,op,deps,it,line,work,key,pattern,width,version,origin,fn in self.code:
            ref=offsets=None
            if key:
                ref=bound.bind[key]
                if version:
                    require(key=="C","unexpected operand version")
                    if version not in versioned:
                        versioned[version]=replace(ref,version=ref.version+version)
                    ref=versioned[version]
                offsets=View(pattern,origin+shift[key])
            out.append(Event(idx,op,deps,it,line,work,key,offsets,width,ref,fn))
        return out
