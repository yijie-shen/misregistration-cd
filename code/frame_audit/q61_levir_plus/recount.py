"""Export Q56 main-layout counts. The earlier arm has its own field, as in blind.py."""
import csv,sys,hashlib
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
F=D.parent
sys.path.insert(0,str(F/'q59_published_tests'))
import os
os.environ.setdefault('WORK','.')
os.environ.setdefault('OUT','.')
from infer import directions,window

def iu(a,b):
    return np.stack([np.count_nonzero(a&b,(1,2)),np.count_nonzero(a|b,(1,2))],1)
def read(x,k,start,end):
    return np.unpackbits(x[k][start:end],axis=-1).astype(bool).reshape(-1,224,224)
def run(src):
    with (src/'overlap.tsv').open() as f: rows=list(csv.DictReader(f,delimiter='\t'))
    a=[r for r in rows if r['split']!='LEVIR-CD+']
    b=[r for r in rows if r['split']=='LEVIR-CD+']
    assert [sum(r['split']==k for r in a) for k in ['train','val','test']]==[445,64,128]
    assert len(b)==348
    old={r[col] for col in ['A_sha256','B_sha256'] for r in a}
    assert all(all(len(r[c])==64 for c in ['A_sha256','B_sha256']) for r in rows)
    assert all(bool(int(r['excluded']))==any(r[c] in old for c in ['A_sha256','B_sha256']) for r in b)
    names=[r['file'] for r in b if not int(r['excluded'])]
    assert len(names)>=328 and names==sorted(set(names))
    with np.load(src/'plus_labels.npz') as z:
        assert z['names'].tolist()==names
        packed=z['y']
    n=16*len(names)
    assert packed.shape==(n,8192)
    models=(F/'q59_published_tests/levir.txt').read_text().splitlines()
    keys=['C_Y','P_Y','P_C','P_TY','TY_Y']
    ds=[4,8,16]
    out=np.zeros((21,3,len(names),len(keys),2),'i8')
    early=np.zeros((21,3,len(names),2),'i8')
    for m,name in enumerate(models):
        f=src/'masks/levirplus'/(name.replace(':','__')+'.npz')
        with np.load(f) as z:
            assert z['names'].tolist()==names and str(z['model'])==name
            x={k:z[k] for k in z.files}
        ref=src/'masks/levir'/f.name
        if ref.exists():
            with np.load(ref) as z:assert str(z['digest'])==str(x['digest'])
        for q,d in enumerate(ds):
            dirs=directions(n,d)
            for i in range(0,n,128):
                sl=slice(i,i+128)
                full=np.unpackbits(packed[sl],axis=-1).reshape(-1,256,256).astype(bool)
                y=full[:,16:240,16:240]
                ty=window(full,d,dirs[sl])
                c,p,e=[read(x,k,i,i+128) for k in ('clean',f'{d}_post',f'{d}_pre')]
                assert y.shape==ty.shape==c.shape==p.shape==e.shape
                # C224 has no context outside the crop; TC_Y is not an E0 score.
                g=slice(i//16,i//16+len(y)//16)
                pairs=[(c,y),(p,y),(p,c),(p,ty),(ty,y)]
                for j,pair in enumerate(pairs):
                    out[m,q,g,j]=iu(*pair).reshape(-1,16,2).sum(1)
                early[m,q,g]=iu(e,y).reshape(-1,16,2).sum(1)
        t,u=out[m,0,:,0].sum(0)
        assert abs(100*t/u-float(x['score']))<1e-8
    counts=D/'counts'
    counts.mkdir(exist_ok=True)
    np.savez_compressed(counts/'main_levirplus.npz',counts=out,earlier=early,
            names=names,models=models,keys=keys,conditions=[f'T:{d}' for d in ds],
            valid_pixels=np.full((3,len(names),3),16*224*224))
    (D/'overlap.tsv').write_bytes((src/'overlap.tsv').read_bytes())
if __name__=='__main__':run(Path(sys.argv[1]))
