"""Replay both label frames, common-valid and full crops. Score with stored Q60 disk."""
import os,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from geometry import F,pub,transform,crops,whole
import tolerance
D=Path(__file__).resolve().parent
K=['C_Y','P_Y','TC_Y','P2_Y','P_TY','TC_TY','TY_Y','C256_Y']
def count(p,y,v):
    a=p&v
    b=y&v
    t=np.count_nonzero(a&b)
    u=np.count_nonzero(a)+np.count_nonzero(b)-t
    return t,u
def fcounts(p,y,v):
    a,b=p&v,y&v
    if p.ndim==2:
        a3=tolerance.dil(p,3)
        b3=tolerance.dil(y,3)
    else:
        a3=np.stack([tolerance.dil(x,3) for x in p])
        b3=np.stack([tolerance.dil(x,3) for x in y])
    return tuple(np.count_nonzero(x) for x in (a,b,a&b3,b&a3))
def score(data):
    src,ds,m=data
    settings=['CARGO_3','CAD','PINF_8'] if ds=='levir' else ['PINF_8','PINF_2','PINF_4']
    f=src/'masks'/ds/(m.replace(':','__')+'.npz')
    with np.load(f) as z:
        arrays=dict(z)
    assert str(arrays['model'])==m
    names=arrays['names'].tolist()
    assert names==sorted(f.name for f in (pub.H/f'{ds}_test/label').glob('*.png') if not f.name.startswith('._'))
    n=len(names)
    tiles=16 if ds=='levir' else 1
    out=np.zeros((3,2,n,len(K),2),'i8')
    valid=np.zeros((3,2,n,3),'i8')
    tol=np.zeros((3,2,n,5,4),'i8')
    for i,name in enumerate(names):
        Y=pub.label(ds,name)
        def unpack(k):
            return np.unpackbits(arrays[k][i*tiles:(i+1)*tiles],axis=1).reshape(tiles,256,256).astype(bool)
        C=whole(unpack('clean'))
        for j,p in enumerate(settings):
            transported,v=transform(p,i,C.astype('u1')+2*Y.astype('u1'),mask=True)
            tc,ty=transported&1>0,transported&2>0
            post,pre=[unpack(p+'_'+s) for s in ('post','pre')]
            if p=='CARGO_3':
                c,y,u=unpack('crop'),crops(Y),crops(C)
            else:
                c,y,u=C,Y,C
                post,pre=whole(post),whole(pre)
            assert y.shape==ty.shape==v.shape==post.shape==pre.shape==c.shape
            for r,mask in enumerate([v,np.ones_like(v)]):
                pairs=[(c,y),(post,y),(tc,y),(pre,y),(post,ty),(tc,ty),(ty,y),(u,y)]
                for a,(x,t) in enumerate(pairs):
                    out[j,r,i,a]=count(x,t,mask)
                    if a<5:tol[j,r,i,a]=fcounts(x,t,mask)
                valid[j,r,i]=[np.count_nonzero(mask & np.ones_like(x)) for x in (post,pre,ty)]
                assert np.ptp(valid[j,r,i])==0
    root=D/'counts'/ds
    root.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(root/f.name,counts=out,models=[m],conditions=settings,
        names=names,keys=K,regions=['valid','whole'],valid_pixels=valid,f1_3=tol,
        digest=arrays['digest'],clean_full=arrays['score'])
    print('scored',ds,m,flush=True)
if __name__=='__main__':
    src,ds=Path(sys.argv[1]),sys.argv[2]
    models=(D/f'{ds}.txt').read_text().splitlines()
    jobs=[(src,ds,m) for m in models if not (D/'counts'/ds/(m.replace(':','__')+'.npz')).exists()]
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(score,jobs):pass
