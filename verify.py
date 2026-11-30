import json
import time
import numpy as np

def dense(q, keys, values, groups):
    s=q@keys[groups].T
    s-=s.max(axis=1,keepdims=True)
    w=np.exp(s)
    return (w@values)/w.sum(axis=1,keepdims=True)

def grouped(q, keys, values, groups):
    sums=np.zeros((len(keys),values.shape[1]),dtype=values.dtype)
    np.add.at(sums,groups,values)
    counts=np.bincount(groups,minlength=len(keys))
    s=q@keys.T
    s-=s.max(axis=1,keepdims=True)
    w=np.exp(s)
    return (w@sums)/(w@counts[:,None])

def causal_dense(q, keys, values, groups):
    s=q@keys[groups].T
    s[np.triu_indices(len(q),1)]=-np.inf
    s-=s.max(axis=1,keepdims=True)
    w=np.exp(s)
    return (w@values)/w.sum(axis=1,keepdims=True)

def causal_grouped(q, keys, values, groups):
    sums=np.zeros((len(keys),values.shape[1]),dtype=values.dtype)
    counts=np.zeros(len(keys),dtype=values.dtype)
    out=np.empty_like(values)
    for i,(x,v,g) in enumerate(zip(q,values,groups,strict=True)):
        sums[g]+=v
        counts[g]+=1
        s=x@keys.T
        s[counts==0]=-np.inf
        w=np.exp(s-s.max())
        out[i]=(w@sums)/(w@counts)
    return out

def check():
    rng=np.random.default_rng(124)
    rows=[]
    for n,u in [(512,32),(1536,32),(3072,32),(1536,1536)]:
        args=(rng.normal(size=(n,16)),rng.normal(size=(u,16)),rng.normal(size=(n,12)),rng.permutation(np.arange(n)%u))
        for variant, pair in [('all', (dense,grouped)),('causal',(causal_dense,causal_grouped))]:
            outs=[]; times=[]
            for f in pair:
                y=f(*args); ts=[]
                for _ in range(5):
                    t=time.perf_counter(); f(*args); ts.append((time.perf_counter()-t)*1000)
                outs.append(y); times.append(float(np.median(ts)))
            np.testing.assert_allclose(*outs,rtol=1e-10,atol=1e-10)
            rows.append(dict(n=n,unique_keys=u,variant=variant,max_abs_error=float(np.max(np.abs(outs[0]-outs[1]))),dense_ms=times[0],grouped_ms=times[1]))
    print(json.dumps(rows,indent=2))

if __name__=='__main__':
    check()

