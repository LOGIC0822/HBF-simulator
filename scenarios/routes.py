from pathlib import Path
import numpy as np

WARM,SAMPLES,CONTEXT=4,20,4096
PROFILES={'zipf12':('qwen',1.2),'zipf06':('qwen',0.6),'grouped':('deepseek',None)}

def generate(out,profile,phase,length):
    model,alpha=PROFILES[profile]
    layers,e,k=(48,128,8) if model=='qwen' else (59,160,6)
    popularity=np.random.default_rng(20261202)
    data=np.lib.format.open_memmap(out/f'{profile}-{phase}.npy',mode='w+',dtype=np.uint8,
                                   shape=(WARM+SAMPLES,layers,length,k))
    for layer in range(layers):
        rank=popularity.permutation(e)
        gp=popularity.permutation(8)
        within=np.array([popularity.permutation(20) for g in range(8)])
        for step in range(WARM+SAMPLES):
            rng=np.random.default_rng([20261202,layer,step,int(phase=='decode')])
            if model=='qwen':
                scores=rng.gumbel(size=(length,e))-alpha*np.log1p(rank)
                ids=np.argpartition(scores,-k,axis=-1)[:,-k:]
                positions=np.argsort(np.take_along_axis(scores,ids,axis=1),axis=1)[:,::-1]
                ids=np.take_along_axis(ids,positions,axis=1)
            else:
                groups=np.argpartition(rng.gumbel(size=(length,8))-.8*np.log1p(gp),-3,axis=1)[:,-3:]
                scores=rng.gumbel(size=(length,3,20))-1.1*np.log1p(within[groups])
                local=np.argsort(scores.reshape(length,60),axis=1)[:,-k:][:,::-1]
                ids=np.take_along_axis(groups,local//20,axis=1)*20+local%20
            data[step,layer]=ids
    data.flush()

def partition(data,start,stop,e):
    local=data[:,:,start:stop,:]
    steps,layers,tokens,k=local.shape
    flat=local.reshape(steps*layers,tokens*k)
    rows=np.arange(len(flat))[:,None]
    counts=np.zeros((len(flat),e),dtype=np.int32)
    first=np.full_like(counts,np.iinfo(np.int32).max)
    np.add.at(counts,(rows,flat),1)
    np.minimum.at(first,(rows,flat),np.arange(tokens*k)[None,:])
    first[counts==0]=-1
    assert np.all(counts.sum(axis=1)==tokens*k)
    return counts.reshape(steps,layers,e),first.reshape(steps,layers,e)


if __name__ == '__main__':
    from argparse import ArgumentParser
    parser = ArgumentParser(description='Regenerate the deterministic MoE v2 route archives')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    for profile in PROFILES:
        for phase, width in (('decode', 768), ('prefill', CONTEXT)):
            generate(args.out, profile, phase, width)
