"""Q11. Frozen BAN vs image-indexed reference options using the archived displacement proxy."""
import argparse,hashlib,json,sys,io
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'q5'))
from frame import Frame
from run import packed
from extract_e0 import digest,rebuild_counts

def counts(p,a,b,dx,dy):
    w=max(abs(dx),abs(dy)); h,n=p.shape
    if min(h,n)<=2*w:raise ValueError('no common area')
    def region(y,x=0,r=0):return y[w-r:h-w-r,w-x:n-w-x]
    c=region(p)
    def record(y):
        t=np.count_nonzero(y&c)
        return [t,np.count_nonzero(c)-t,np.count_nonzero(y)-t]
    y,z=region(a),region(b)
    out=[record(y|z)]
    for x,r in ((dx,dy),(-dy,dx),(-dx,-dy),(dy,-dx)):
        out.append(record(y|region(b,-x,-r)))
        out.append(record(z|region(a,x,r)))
    return np.array(out,dtype='i8')

def extract(base,dst):
    from PIL import Image
    source=base/'results'/'s2looking'
    flow=source/'s2looking_full.json'
    assert digest(flow)=='d50052ade1302a640b5753a6dd35c848e4d072f931099107a327992b4c005d1a'
    pred=source/'ban_s2looking.npz'
    lab=base/'s2looking/test'
    rows=json.loads(flow.read_text())['rows']
    idx={r['pair']:r for r in rows}
    dg=hashlib.sha256();raw=[];mag=[];ignored=[];no_area=[]
    with np.load(pred,allow_pickle=False) as z:
        names=z['names'].tolist(); p=z['packed']
        assert len(names)==len(idx)==len(rows)==len(p)==1000 and set(names)==set(idx)
        h,w=map(int,z['shape']);assert (h,w)==(1024,1024)
        for name,x in zip(names,p):
            meta=idx[name]
            if 'flow' not in meta or not np.all(np.isfinite(meta['flow'])):
                ignored.append(name);continue
            dx,dy=map(int,np.rint(meta['flow']))
            if 2*max(abs(dx),abs(dy))>=min(h,w):no_area.append(name);continue
            masks=[]
            for key in ['label','label1','label2']:
                img=(lab/key/name).read_bytes()
                dg.update((key+'/'+name+'\0').encode()+hashlib.sha256(img).digest())
                with Image.open(io.BytesIO(img)) as im:
                    a=np.asarray(im);m=(a.max(-1) if a.ndim==3 else a)>0
                    masks.append(m)
            y,a,b=masks
            assert np.array_equal(y,a|b) and int(a.sum())==meta['n1'] and int(b.sum())==meta['n2']
            cc=counts(np.unpackbits(x).reshape(h,w).astype(bool),a,b,dx,dy)
            mag.append(meta['flow']);raw.append(cc)
            if len(raw)%250==0:print(len(raw),flush=True)
    dst.mkdir(parents=True)
    np.savez_compressed(dst/'counts.npz',counts=np.stack(raw),flow=np.asarray(mag))
    meta=dict(prediction=digest(pred),motion=digest(flow),label_stream=dg.hexdigest(),ignored=len(ignored),
              without_support=len(no_area),used=len(raw),sha256=digest(dst/'counts.npz'))
    with (dst/'meta.json').open('x') as f:json.dump(meta,f,indent=2,sort_keys=True)
    print(meta,flush=True)

def scores(x):
    s=x.sum(-1)
    w=np.divide(100.*x[...,0],s,out=np.zeros_like(s,dtype=float),where=s!=0)
    a=w[...,1]-w[...,0];b=w[...,2]-w[...,0]
    direction=w[...,1:3].mean(-1)-w[...,3:].mean(-1)
    return np.concatenate([w,np.stack([a,b,direction],axis=-1)],axis=-1)
def assess(x,reps):
    n=len(x)
    total=scores(x.sum(0))
    rng=np.random.default_rng(2026);samples=[]
    for i in range(0,reps,128):
        k=min(128,reps-i)
        ix=rng.integers(0,n,size=(k,n),dtype='i4')
        draws=np.bincount((ix+n*np.arange(k)[:,None]).ravel(),minlength=k*n).reshape(k,n)
        pooled=(draws.astype('f8')@x.reshape(n,-1)).reshape(k,9,3)
        samples.append(scores(pooled))
    q=np.quantile(np.vstack(samples),[.025,.975],axis=0)
    fields=['official','image1','image2','r90_1','r90_2','r180_1','r180_2','r270_1','r270_2','change1','change2','direction']
    result={k:dict(value=float(total[j]),lo=float(q[0,j]),hi=float(q[1,j])) for j,k in enumerate(fields)}
    ground,p,h=rebuild_counts(x[None,:,1:3,:])
    f=Frame(ground,p.sum(1),h)
    low,z=f.extreme(0,False);high,v=f.extreme(0,True)
    def ok(s):return s['value']>=1 and s['lo']>0
    result.update(N=n,min_f1=float(100*low),max_f1=float(100*high),min_bits=packed(z),max_bits=packed(v),
        official_f1=float(200*total[0]/(100+total[0])),pass_gate=bool((ok(result['change1']) or ok(result['change2'])) and ok(result['direction'])))
    return result
def run(folder,out,reps=20000):
    meta=json.loads((folder/'meta.json').read_text())
    assert digest(folder/'counts.npz')==meta['sha256']
    with np.load(folder/'counts.npz') as f:
        x=f['counts'];mag=np.hypot(*f['flow'].T)
    groups=dict(main=(mag>=1)&(mag<=8),all=np.isfinite(mag),under4=mag<4,
                four_to_eight=(mag>=4)&(mag<8),eight_plus=mag>=8)
    obj={'notes':'Primary gate only main. Flow array is rounded as archived.', 'reps':reps,
         'results':{key:assess(x[use],reps) for key,use in groups.items() if np.any(use)}}
    out.mkdir(parents=True)
    with (out/'summary.json').open('x') as f:json.dump(obj,f,indent=2,sort_keys=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('input','out'):p.add_argument('--'+key,required=True,type=Path)
    p.add_argument('--base',type=Path)
    a=p.parse_args()
    if a.base:extract(a.base,a.input)
    run(a.input,a.out)
