"""Replay independent native probe loops and the archived Prefill SASS."""
from collections import Counter
from dataclasses import replace
import re

from ..references import EVIDENCE_ROOT, SOFT
from .instructions import convert

PHASE = EVIDENCE_ROOT / 'qwen3-prefill-attention-phase-timing-20261126'

MODES = ('ex2_chain', 'ex2_stream', 'shuffle_chain', 'shuffle_stream', 'layout',
         'mixed', 'mixed_wide', 'control_barrier')


def instructions(text, prefill=False):
    for inst in convert(text, prefill=prefill):
        role = 13 if inst.opcode == 'MUFU.EX2' else 14 if inst.opcode.startswith('SHFL.') else inst.data[0]
        yield replace(inst, data=(role, *inst.data[1:]))


def probe_loops():
    text = (SOFT/'probe/softmax_probe.sass').read_text()
    text = re.sub(r'^\s*//##[^\n]*\n', '\n', text, flags=re.M)
    sections = re.split(r'^\.text\._Z5probeIL4Mode(\d)EEviP6SamplePj:\s*$', text, flags=re.M)
    assert len(sections) == 17
    loops = {}
    for j in range(1, len(sections), 2):
        name = MODES[int(sections[j])]
        body = sections[j+1].split('//---------------------', 1)[0]
        code = list(instructions(body))
        labels = {label:int(pc, 16) for label,pc in re.findall(
            r'^(\.L_\w+):\s+?/\*([\da-f]+)\*/',body,flags=re.M)}
        candidates = []
        for inst in code:
            branch = re.search(r'\((\.L_\w+)\)',inst.raw)
            if inst.opcode == 'BRA' and branch and labels[branch[1]] < inst.pc:
                candidates.append([i for i in code if labels[branch[1]] <= i.pc <= inst.pc])
        loop, = candidates
        counts = Counter(i.opcode.split('.')[0] for i in loop)
        assert (counts['MUFU'], counts['SHFL'], counts['BAR']) == {
            'ex2_chain': (8,0,0), 'ex2_stream': (8,0,0),
            'shuffle_chain': (0,8,0), 'shuffle_stream': (0,8,0),
            'layout': (0,0,2), 'mixed': (8,8,2),
            'mixed_wide': (8,12,2), 'control_barrier': (0,0,2),
        }[name], (name, counts)
        loops[name] = loop
    return loops


def hardware(base, warps, miss, pipe):
    ns_to_cycles = base['sm_mhz'] / 1000
    # The last field enables decoded LDSM/HMMA fragment-register dependencies.
    return (
        pipe['ldsm_latency_cycles'], pipe['hmma_latency_cycles'], pipe['hmma_issue_cycles'],
        pipe['smem_warp_service_cycles'], 19, 23, base['l2_lookup_ns'] * ns_to_cycles,
        base['hbm_extra_ns'] * ns_to_cycles * miss, 33, warps * 32 / base['barrier_threads'],
        128 / base['scalar_instructions'], 128 / base['sfu_results'],
        pipe.get('mio_issue_gap_cycles', 0), int(pipe['explicit_operand_edges']),
    )


class Engine:
    def __init__(self, binary):
        self.binary = binary
        self.programs = probe_loops()
        self.programs['prefill'] = list(instructions((PHASE/'ir/archive.sass').read_text(), prefill=True))
        self.index = {key:i for i,key in enumerate(self.programs)}
        lines = [str(len(self.programs))]
        for code in self.programs.values():
            lines.append(str(len(code)))
            lines.extend(' '.join(map(str, inst.data)) for inst in code)
        self.header = '\n'.join(lines)+'\n'

    def run(self, cases):
        import csv
        import io
        import subprocess

        commands = []
        for tag, prog, warps, h, path in cases:
            commands.append(' '.join(map(str, (tag, self.index[prog], warps, *h, len(path),
                                              *(value for seg in path for value in seg)))))
        result = subprocess.run([str(self.binary)],
                                input=self.header+'\n'.join(commands)+'\n',
                                text=True, capture_output=True, check=True)
        rows = {row['case']:row for row in csv.DictReader(io.StringIO(result.stdout))}
        assert len(rows) == len(commands)
        return rows
