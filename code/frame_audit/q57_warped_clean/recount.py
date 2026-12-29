"""Q57, CPU only. Q56 directions, condition streams, cyclic permutations and bit masks."""
import sys,io,csv,zipfile,zlib,os
from pathlib import Path
import numpy as np
from PIL import Image
D=Path(__file__).resolve().parent
F=D.parent
sys.path[:0]=[str(F/'q56_blind'),str(F.parent/'scripts')]
import blind as b
from visible_share import half
from floor import derange,CONDS
from concurrent.futures import ProcessPoolExecutor
K=['C_Y','P_Y','TC_Y','P2_Y','P_TY','C256_Y','TH_Y','TA_Y','TC_TY','TH_TY','TA_TY']
def pairs(x,y):
    return np.stack((x[...,0],x.sum(-1)),axis=-1) if y is None else np.stack([(x&y).sum((-1,-2)),(x|y).sum((-1,-2))],-1)
def label_source(ds,src,names):
    if ds=='jl1':
        with zipfile.ZipFile(src/'jl1_labels.zip') as z:
            lookup={Path(k).stem:k for k in z.namelist()}
            for n in names:
                im=np.asarray(Image.open(io.BytesIO(z.read(lookup[Path(n).stem]))))
                yield (im.max(-1) if im.ndim==3 else im)>0
    elif ds=='dsifn':
        seq=[]
        for p in sorted(src.glob('test*.zip')):
            with zipfile.ZipFile(p) as z:
                for k in sorted(z.namelist()):
                    seq.append(np.asarray(Image.open(io.BytesIO(z.read(k))).convert('L'))>127)
        assert len(seq)==len(names)
        for n in names:yield seq[int(Path(n).stem.split('_')[-1])]
    else:
        for n in names:yield b.label(ds,n)
def count(x,y,v):
    return np.array([np.count_nonzero(x&y&v),np.count_nonzero((x|y)&v)])
def stats(c,y,tc,th,ta,ty,v):
    return [count(p,r,v) for p,r in ((c,y),(tc,y),(th,y),(ta,y),(tc,ty),(th,ty),(ta,ty))]
def run(task):
    ds,m,source,target=task
    path=source/f"{ds}_{m.replace(':','__')}.npz"
    with np.load(path) as z:
        names=list(dict.fromkeys(k.split('#')[0] for k in z['names']))
        N=len(names)
        k=len(z['names'])//N
        assert names==sorted(names) and z['names'].tolist()==[n+'#'+str(j) for n in names for j in range(k)]
        slots=z['slots'].tolist()
        cond=z['conditions'].tolist()
        a=z['counts'].astype('i8').reshape(N,k,7,7,3).sum(1)
        cl=z['clean']
    s=round(k**.5)*256
    C=[b.whole([b.unp(q) for q in x],s) for x in cl.reshape(N,k,-1)]
    Y=list(label_source(ds,source,names))
    assert all(y.shape==(s,s) for y in Y)
    assert np.array_equal([y.sum() for y in Y],a[:,0,slots.index('clean_full')][:,[0,2]].sum(1))
    H=[half(c,i) for i,c in enumerate(C)]
    pi=derange(N)
    perm=np.random.default_rng([2026,58]).permutation(N)
    other=np.empty(N,int)
    other[perm]=np.roll(perm,1)
    # The same two-dimensional valid region applies to all scores. Pack 20 floor draws once.
    enc=[(c.astype('u1')+2*h+4*H[o]+8*y).astype('u1') for c,h,o,y in zip(C,H,other,Y)]
    X=np.zeros((9,N,len(K),2),dtype='i8')
    U=np.zeros((9,N,20,2),'i8')
    V=np.zeros((9,N,3),'i8')
    for j,p in enumerate(CONDS):
        rng=np.random.default_rng([2026,zlib.crc32(p.encode())])
        for q,slot in enumerate(['clean_V','P1_V','P2_V','P3_V']):
            X[j,:,[0,1,3,4][q]]=pairs(a[:,cond.index(p),slots.index(slot)],None)
        for i,(c,y) in enumerate(zip(C,Y)):
            t=b.rc.sample_cond(p,rng,s)
            v=b.base.valid(t)
            V[j,i]=v.sum()
            w=b.base.warp(enc[i],t,nearest=True)
            tc,th,tf,ty=[(w&r)>0 for r in (1,2,4,8)]
            data=stats(c,y,tc,th,tc|tf,ty,v)
            X[j,i,[5,2,6,7,8,9,10]]=data
            for l,o in enumerate(pi[:,i]):U[j,i,l]=count(C[o],y,v)
    assert np.all(np.ptp(V[:6],axis=-1)==0)
    J=lambda x:100.*x[...,0]/np.maximum(x[...,1],1)
    drift=abs(J(X[:6,:,0].sum(1))-J(X[:6,:,5].sum(1))).max()
    assert drift<=.3,(m,ds,drift)
    with np.load(F/'evidence/e0a'/f'{ds}.npz') as z:
        e=z['models'].tolist()
        if m in e:
            mi=e.index(m)
            c0=z['c0'][mi].astype('i8')
            a=z['c'][mi,:,:,:,1].astype('i8')
            dirs=z['dirs']
    settings=list(CONDS)
    if m in e:
        for d0,d in enumerate([4,8,16]):
            j=d0+6
            settings.append(f'crop:{d}')
            for q,x in zip([0,1,3,4],[c0,a[:,d0,0,0],a[:,d0,1,0],a[:,d0,0,1]]):
                X[j,:,q]=pairs(x.reshape(N,k,3).sum(1),None)
            V[j]=k*224**2
            for i,(c,y) in enumerate(zip(C,Y)):
                for l,(cc,yy,pix) in enumerate(zip(b.rc.tiles(c),b.rc.tiles(y),b.rc.tiles(enc[i]))):
                    dx,dy=((d,0),(-d,0),(0,d),(0,-d))[dirs[i*k+l,d0]]
                    w=pix[16-dy:240-dy,16-dx:240-dx]
                    tc,th,tf,ty=[(w&r)>0 for r in (1,2,4,8)]
                    center=np.s_[16:240,16:240]
                    assert yy[center].sum()==c0[i*k+l,[0,2]].sum()
                    X[j,i,[5,2,6,7,8,9,10]]+=stats(cc[center],yy[center],tc,th,tc|tf,ty,True)
                    for r,o in enumerate(pi[:,i]):U[j,i,r]+=count(b.rc.tiles(C[o])[l][center],yy[center],True)
    n=len(settings)
    target.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(target/path.name,counts=X[:n],floor=U[:n],valid_pixels=V[:n],model=m,
        ds=ds,names=names,keys=K,conditions=settings)
    print('OK',ds,m,n,'max drift',drift,flush=True)
if __name__=='__main__':
    src=Path(sys.argv[1])
    dst=D/'counts'
    rows=csv.DictReader((D/'assets.tsv').open(),delimiter='\t')
    tasks=[(r['dataset'],r['model'],src,dst) for r in rows if r['scope']=='Q57' and (not sys.argv[2:] or r['dataset'] in sys.argv[2:])]
    with ProcessPoolExecutor(3) as executor:
        for x in executor.map(run,tasks):pass
