"""Translate known SM80 cubin instructions and warp-fragment registers into simulator IR."""
from dataclasses import dataclass
import re


EXECUTION=('misc','fp32','int32','sfu','ldm','sts','lds','mma','ldg','local','stg','barrier','ldg_base')
FP32={'FADD','FMUL','FFMA'}
INT32={'IADD3','IMAD','LOP3','SHF','IMNMX'}
REGISTER=re.compile(r'\bR(\d+)\b')
STEM=re.compile(r'/\*([0-9a-f]+)\*/\s+(?:(@\S+)\s+)?([\w.]+)([^;\n]*);[^\n]*\n\s*/\*\s*0x([0-9a-f]+)')

@dataclass(frozen=True)
class Instruction:
    pc:int
    opcode:str
    raw:str
    data:tuple


def encode_operand(op, args):
    name=op.split('.')[0]
    argv=args.split(',')
    token_width=1
    outidx=0
    if name in ('BRA','CALL','RET','BAR','EXIT','MEMBAR','NOP','STL','STG','STS','FSETP','ISETP','PLOP3','BSSY','BSYNC'):
        outidx=-1
    elif name=='SHFL':
        outidx=1 if argv[0].strip().startswith('P') else 0
    if name=='HMMA':
        assert len(argv)==4
        reads, writes=set(),set()
        for i,(val,width) in enumerate(zip(argv,(4,4,2,4))):
            reg=REGISTER.search(val)
            if reg:
                r=int(reg[1])
                (writes if i==0 else reads).update(range(r,r+width))
        return sorted(reads),sorted(writes)
    if name=='LDSM':
        assert op.endswith('.4')
        token_width=4
    elif name in ('LDG','LDL','LDS','LDC','MOV','IADD3','IMAD'):
        if '.128' in op:
            token_width=4
        elif '.64' in op or '.WIDE' in op:
            token_width=2
    reads,writes=set(),set()
    for k,arg in enumerate(argv):
        for reg in REGISTER.finditer(arg):
            r=int(reg[1])
            if k==outidx:
                writes.update(range(r,r+token_width))
            else:
                width=2 if arg[reg.end():].startswith('.64') else 1
                if name in ('STS','STG') and k==1 and '.128' in op:
                    width=4
                reads.update(range(r,r+width))
    return sorted(reads),sorted(writes)


def convert(text,prefill=False):
    code=[]
    mapping={'MUFU':'sfu','LDSM':'ldm','STS':'sts','LDS':'lds','HMMA':'mma',
             'LDG':'ldg','STL':'local','LDL':'local','STG':'stg','BAR':'barrier'}
    for pc,pred,op,args,high in STEM.findall(text):
        name=op.split('.')[0]
        role='fp32' if name in FP32 else 'int32' if name in INT32 else mapping.get(name,'misc')
        if prefill and role=='ldg' and not 0xa010<=int(pc,16)<0x12560:
            role='ldg_base'
        bits=int(high,16)>>41
        reads,writes=encode_operand(op,args)
        assert all(0<=r<256 for r in (*reads,*writes))
        payload=(EXECUTION.index(role),int(pred=='@!PT'),max(1,bits&15),(bits>>11)&63,
                 (bits>>5)&7,(bits>>8)&7,len(reads),len(writes),*reads,*writes)
        code.append(Instruction(int(pc,16),op,args.strip(),payload))
    return code


def prefill_path(n):
    return [
        (0,0x1910//16+1,1), (0x9580//16,0xa010//16,1),
        (0xa010//16,0x12560//16,n-1), (0xa010//16,0x12550//16,1),
        (0x12560//16,0x14140//16,1),
    ]
