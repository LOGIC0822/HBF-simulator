"""SM80 SASS schedule replay for the three archived Qwen3 Attention cubins."""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from heapq import heapify, heapreplace
from math import ceil, prod
import re


from ..references import EVIDENCE_ROOT


ROOT = EVIDENCE_ROOT / 'qwen3-decode-attention-refine-20261126'
ROLES = {'prefill_attention', 'decode_attention_tiles', 'decode_attention_reduce'}
SPEC = {
    '_fwd_kernel': (255, 256, 65536),
    '_fwd_grouped_kernel_stage1': (72, 128, 21504),
    '_fwd_kernel_stage2': (27, 128, 0),
}
# CuAssembler documents the packed 17-bit SM80 schedule at high-word bits 41..57.
INSTRUCTION = re.compile(r'/\*([0-9a-f]+)\*/\s+(?:(@\S+)\s+)?([\w.]+)([^;\n]*);[^\n]*\n\s*/\*\s*0x([0-9a-f]+)')
L1_CYCLES = 33
SHARED_READ_CYCLES = 23
SHARED_WRITE_CYCLES = 19


@dataclass(frozen=True)
class Instruction:
    pc: int
    op: str
    predicate: str
    operand: str
    stall: int
    wait: tuple
    read_barrier: int
    write_barrier: int


@lru_cache(maxsize=None)
def instruction_map(name):
    sass = (ROOT / 'ir' / f'{name}.sass').read_text()
    assert f'SHI_REGISTERS={SPEC[name][0]}' in sass
    instructions = {}
    for pc, pred, op, arg, high in INSTRUCTION.findall(sass):
        bits = int(high, 16) >> 41
        pc = int(pc, 16)
        instructions[pc] = Instruction(pc, op.split('.')[0], pred, arg.strip(), max(1, bits & 15),
                                       tuple(i for i in range(6) if bits & (1 << (11+i))),
                                       (bits >> 8) & 7, (bits >> 5) & 7)
    assert instructions and sorted(instructions) == list(range(0, max(instructions)+16, 16))
    return instructions


@dataclass
class Warp:
    ready: float
    board: list
    copies_ready: float = 0
    stores_ready: float = 0
    barrier_epoch: int = -1


def block(name, start, end):
    instructions = instruction_map(name)
    return tuple(instructions[pc] for pc in range(start, end+16, 16))


@lru_cache(maxsize=None)
def prefill_instruction_path(panels):
    # Zero cached prefix takes the branch at 0x1910 to the new-token loop setup.
    # On exit from the loop the compiler's forward CALL jumps to the epilogue.
    start = block('_fwd_kernel', 0, 0x1910) + block('_fwd_kernel', 0x9580, 0xa000)
    # Bound the loop by its disassembler label from the captured cubin.
    loop = block('_fwd_kernel', 0xa010, 0x12550)
    tail = block('_fwd_kernel', 0x12560, 0x14130)
    return start + loop * (panels-1) + loop[:-1] + tail


@lru_cache(maxsize=None)
def stage1_instruction_path(panels):
    name = '_fwd_grouped_kernel_stage1'
    front = block(name, 0, 0x17e0)
    loop = block(name, 0x17f0, 0x30d0)
    tail = block(name, 0x30e0, 0x3df0)
    return front + loop * (panels-1) + loop[:-1] + tail


@lru_cache(maxsize=None)
def stage2_instruction_path(splits):
    assert 1 <= splits <= 8
    name = '_fwd_kernel_stage2'
    # Split 0 is predicated. Seven uniform branches skip later inactive split bodies.
    branches = (0x730, 0x8e0, 0xab0, 0xc80, 0xe40, 0x1010, 0x11e0, 0x13a0)
    if splits == 8:
        return block(name, 0, 0x1520)
    return block(name, 0, branches[splits-1]) + tuple(
        instruction_map(name)[pc] for pc in branches[splits:-1]
    ) + block(name, 0x13a0, 0x1520)


def replay_cta(path, warp_count, hw, miss, role):
    """One representative warp per scheduler slot; block barriers synchronize representatives."""
    clock = 1000 / hw['sm_mhz']
    l2_cycles = hw['l2_lookup_ns'] / clock
    dram_extra = hw['hbm_extra_ns'] / clock
    barrier_cycles = warp_count * 32 / hw['barrier_threads']
    warp_slots = ceil(warp_count / hw['warp_issue'])
    warps = [Warp(0.0, [0.0] * 6) for _ in range(warp_slots)]
    positions = [0] * warp_slots
    available = 0.0
    sfu_issue = 0.0
    while True:
        runnable = [(max(warp.ready, available), i) for i, warp in enumerate(warps)
                    if positions[i] < len(path) and warp.barrier_epoch == -1]
        if not runnable:
            assert all(i == len(path) for i in positions)
            break
        # Compare eligibility including hardware fences when choosing the next warp.
        def eligible(slot):
            w = warps[slot]
            inst = path[positions[slot]]
            t = max(w.ready, available, *(w.board[b] for b in inst.wait))
            if inst.op == 'DEPBAR':
                return max(t, w.copies_ready)
            if inst.op == 'MUFU':
                return max(t, sfu_issue)
            return t

        t, i = min((eligible(slot), slot) for _, slot in runnable)
        warp, index = warps[i], positions[i]
        ins = path[index]
        positions[i] += 1
        available = t + 1
        warp.ready = t + ins.stall
        if ins.predicate == '@!PT':
            continue
        if ins.op == 'MUFU':
            sfu_issue = t + (32 * hw['warp_issue'] / hw['sfu_results'])
        if ins.op == 'BAR':
            warp.barrier_epoch = index
            if all(w.barrier_epoch == index for w in warps):
                release = max(w.ready for w in warps)
                for w in warps:
                    w.ready = max(release, t + barrier_cycles)
                    w.barrier_epoch = -1
        latency = 0.0
        if ins.op == 'LDG':
            # Ordinary global loads can hit L1. First access uses L2, while local
            # register spills below use the already-written CTA-local stack.
            latency = l2_cycles
            if role == 'prefill_attention' and 0xa010 <= ins.pc <= 0x12550:
                latency += miss * dram_extra
        elif ins.op == 'LDGSTS':
            latency = l2_cycles + miss * dram_extra
            warp.copies_ready = max(warp.copies_ready, t+latency)
        elif ins.op in ('LDSM', 'LDS'):
            latency = SHARED_READ_CYCLES
        elif ins.op == 'STS':
            latency = SHARED_WRITE_CYCLES
        elif ins.op in ('LDL', 'STL'):
            latency = L1_CYCLES
        elif ins.op == 'STG':
            latency = l2_cycles
            warp.stores_ready = max(warp.stores_ready, t+latency)
        elif ins.op in ('LDGDEPBAR', 'DEPBAR'):
            # The explicit async-group wait owns completion. The ordinary
            # scoreboard observes issue for these bookkeeping instructions.
            latency = 1.0
        if ins.write_barrier < 6:
            warp.board[ins.write_barrier] = max(warp.board[ins.write_barrier], t+max(latency, ins.stall))
        if ins.read_barrier < 6:
            warp.board[ins.read_barrier] = max(warp.board[ins.read_barrier], t+max(1, ins.stall))
    return max(max(w.ready,w.stores_ready,w.copies_ready) for w in warps)*clock


class Attention:
    def __init__(self, hardware):
        self.hw = hardware
        self.memo = {}

    def cta(self, role, work_size, warps, miss):
        lookup = self.memo
        key = role, work_size, warps, miss
        if key not in lookup:
            generator = {'prefill_attention':prefill_instruction_path,
                         'decode_attention_tiles':stage1_instruction_path,
                         'decode_attention_reduce':stage2_instruction_path}[role]
            lookup[key] = replay_cta(generator(work_size), warps, self.hw, miss, role)
        return lookup[key]

    def __call__(self, work, node, hbm_read, dirty_write):
        role, symbol = node['role'], node['kernel']
        assert SPEC[symbol] == (node['registers'], prod(node['block']), node['smem'])
        read = sum(a.logical for a in work.reads)
        write = sum(a.logical for a in work.writes)
        # The previous request-level cache ledger supplies read-miss bytes. Use
        # the same ledger for latency and the global bandwidth lower bounds.
        miss = min(1.0, hbm_read / read)
        if role == 'decode_attention_tiles':
            counts = tuple(step for count,step in work.groups for _ in range(count))
        elif role == 'decode_attention_reduce':
            context = node['context']
            splits = 8
            chunk = ceil(ceil(context/splits)/32)*32
            counts = (ceil(context/chunk),)*prod(node['grid'])
        else:
            assert node['m'] == 2048 and node['context'] == 2048
            counts = tuple(step for count,step in work.groups for _ in range(count))
        assert len(counts) == prod(node['grid'])
        cta_warps = prod(node['block'])//32
        # Prefill is register-limited to one resident CTA. Both Decode grids
        # have fewer CTAs than SMs, so one CTA starts per SM in this dispatch.
        free = [0.0]*self.hw['sms']
        heapify(free)
        for count in counts:
            heapreplace(free, free[0]+self.cta(role, count, cta_warps, miss))
        return max(max(free), (read+write)/self.hw['l2_bw'],
                   (hbm_read+dirty_write)/self.hw['hbm_bw'])


def instruction_summary():
    windows = {
        'prefill_causal_tile': block('_fwd_kernel', 0xa010, 0x12550),
        'decode_stage1_kv_tile': block('_fwd_grouped_kernel_stage1', 0x17f0, 0x30d0),
        'decode_stage2_eight_splits': block('_fwd_kernel_stage2', 0, 0x1520),
    }
    return {name:{'instructions':len(instructions), 'opcodes':dict(Counter(i.op for i in instructions)),
                  'pc':[hex(instructions[0].pc),hex(instructions[-1].pc)]}
            for name,instructions in windows.items()}
