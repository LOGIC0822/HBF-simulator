"""Use the known SM80 binary paths, including the formerly skipped cached-prefix loop."""
from functools import lru_cache
import hashlib

from elftools.elf.elffile import ELFFile

from ..references import BENCHMARK, PREV, SOFT, load
from .attention import replay_cta, stage1_instruction_path, stage2_instruction_path
from .softmax_engine import Engine, hardware
from .instructions import prefill_path


def validate_machine_code():
    spellings=('_fwd_kernel','_fwd_grouped_kernel_stage1','_fwd_kernel_stage2')
    for name in spellings:
        fresh,=tuple((BENCHMARK/'raw/triton').rglob(name+'.cubin'))
        archive=PREV/'ir'/name/(name+'.cubin')
        def digest(path):
            with path.open('rb') as stream:
                code=ELFFile(stream).get_section_by_name('.text.'+name).data()
            return hashlib.sha256(code).hexdigest()
        if digest(fresh) != digest(archive):
            raise ValueError(f"Attention machine code differs between {fresh} and {archive}")


def prefill_prefix_path(causal,prefix):
    simple=prefill_path(causal)
    if not prefix:
        return simple
    return [simple[0],(0x1920//16,0x1df0//16,1),(0x1df0//16,0x9580//16,prefix-1),
            (0x1df0//16,0x9570//16,1),*simple[1:]]


class SASS:
    def __init__(self,hw,binary):
        validate_machine_code()
        self.hw=hw
        engine=Engine(binary)
        contract=load(SOFT/'prediction_contract.json')
        config=hardware(hw,8,0,contract['prior_pipeline'])+tuple(
            contract['probe_parameters']['variants']['probe_gates'])
        pairs=[(a,b) for a,b in ((1,0),(2,0),(8,0),(16,0),(32,0),(1,1),(1,2),(1,8),(1,16),(1,32),(8,8))]
        values=engine.run([(f'{a}:{b}','prefill',8,config,prefill_prefix_path(a,b)) for a,b in pairs])
        self.pref={k:float(values[f'{k[0]}:{k[1]}']['cycles'])*1000/hw['sm_mhz'] for k in pairs}
        # Long trips repeat a native steady block. These are replay-derived
        # slopes, not regressions against profiled Attention.
        self.causal_slope=(self.pref[32,0]-self.pref[16,0])/16
        self.cached_slope=(self.pref[1,32]-self.pref[1,16])/16
        self.cached_start=self.pref[1,16]-16*self.cached_slope-self.pref[1,0]
        self.decode={n:replay_cta(stage1_instruction_path(n),4,hw,1,'decode_attention_tiles') for n in (1,2,8,16)}
        self.decode_slope=(self.decode[16]-self.decode[8])/8

    @lru_cache(maxsize=None)
    def __call__(self,kind,steps,prefix=0):
        if kind=='prefill':
            if (steps,prefix) in self.pref:
                return self.pref[steps,prefix]
            head=self.pref.get((steps,0),self.pref[1,0]+(steps-1)*self.causal_slope)
            if prefix:
                cost=self.pref.get((1,prefix),self.pref[1,0]+self.cached_start+prefix*self.cached_slope)
                head+=cost-self.pref[1,0]
            return head
        if kind=='stage1':
            return self.decode.get(steps,self.decode[16]+(steps-16)*self.decode_slope)
        return replay_cta(stage2_instruction_path(steps),4,self.hw,0,'decode_attention_reduce')
