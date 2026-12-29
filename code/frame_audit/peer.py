"""Audit reference-frame sensitivity without test labels. This file requires NumPy only.

counts() accepts clean and perturbed binary masks. The result [M,2,8] can be
summed across batches before score(). Axis 1 is [peers, self]. A low
estimated denominator produces share=None, never a clipped estimate.
"""
from fractions import Fraction
from statistics import median
import argparse,json
from pathlib import Path
import numpy as np

def binary(a):
    a=np.asarray(a)
    if a.dtype!=np.bool_ and not np.isin(a,[0,1]).all():raise ValueError('expected 0/1 masks')
    return a.astype(bool,copy=False)

def score(count):
    """Scores in IoU points. The signed ratio is dimensionless."""
    if len(count)!=8 or any(not isinstance(i,(int,np.integer)) for i in count):
        raise ValueError('expected eight integer counts')
    n,c,p,y,t,a,b,e=map(int,count)
    if n<=0 or not all(0<=i<=min(u,v)<=max(u,v)<=u+v-i<=n
                       for u,v,i in ((c,y,a),(p,y,b),(p,t,e))):
        raise ValueError('empty support or incompatible intersection')
    j=lambda hit,u:Fraction(hit,u) if u else Fraction(0)
    clean,fixed,follow=j(a,c+y-a),j(b,p+y-b),j(e,p+t-e)
    loss=clean-fixed
    accepted=loss>=Fraction(3,100)
    return dict(clean=float(100*clean),fixed=float(100*fixed),follow=float(100*follow),
                loss=float(100*loss),eligible=accepted,
                share=float((follow-fixed)/loss) if accepted else None)

def prepare(clean,perturbed,offsets,lookup,valid):
    c,p=map(binary,(clean,perturbed))
    if c.ndim!=4 or c.shape!=p.shape or not c.size:
        raise ValueError('expected matching [models, images, height, width] arrays')
    _,k,h,w=c.shape
    if (offsets is None)==(lookup is None):raise ValueError('provide offsets or lookup exclusively')
    if offsets is not None:
        d=np.asarray(offsets)
        if d.shape!=(k,2) or d.dtype.kind not in 'iu':raise ValueError('integer [K,2] dx,dy')
        def warp(z):
            out=np.zeros_like(z)
            for i,(dx,dy) in enumerate(d):
                x,y=int(dx),int(dy)
                if abs(x)>=w or abs(y)>=h:continue
                j,l=max(x,0),max(y,0)
                a,b=max(-x,0),max(-y,0)
                out[i,l:h-b,j:w-a]=z[i,b:h-l,a:w-j]
            return out
        support=warp(np.ones((k,h,w),dtype=bool))
    else:
        ix=np.asarray(lookup)
        if (ix.shape!=(k,h,w) or ix.dtype.kind not in 'iu' or
                int(ix.min())< -1 or int(ix.max())>=h*w):
            raise ValueError('expected integer [K,H,W] inverse indices in [-1,H*W)')
        support=ix>=0
        idx=np.maximum(ix,0).astype(np.intp,copy=False).reshape(k,-1)
        def warp(z):
            return np.take_along_axis(z.reshape(k,-1),idx,axis=1).reshape(k,h,w)
    v=support if valid is None else binary(valid)
    if v.shape!=c.shape[1:] or (v&~support).any() or not v.any():raise ValueError('invalid common support')
    return c,p,warp,v

def tally(c,p,z,t,v):
    def n(a):return np.count_nonzero(a&v)
    return np.array([np.count_nonzero(v),n(c),n(p),n(z),n(t),n(c&z),n(p&z),n(p&t)],dtype=np.int64)

def with_reference(clean,perturbed,ref,offsets=None,valid=None,*,lookup=None):
    """Validation only. Use an explicit reference for each target's three terms."""
    c,p,warp,v=prepare(clean,perturbed,offsets,lookup,valid)
    z=binary(ref)
    if z.shape!=c.shape[1:]:raise ValueError('bad reference shape')
    t=warp(z)
    return np.stack([tally(a,b,z,t,v) for a,b in zip(c,p)])

def identifiers(names,n):
    if names is None:return list(map(str,range(n)))
    if np.ndim(names)!=1 or len(names)!=n or len(set(map(str,names)))!=n or any(
            not isinstance(v,str) or not v or v!=v.strip() for v in names):
        raise ValueError('one distinct model ID per row required')
    return list(map(str,names))

def peer_set(c,names,voters,voter_names):
    ids=identifiers(names,len(c))
    if voters is None:
        if voter_names is not None or len(c)<3:raise ValueError('use at least 3 detectors, or supply external voters')
        return c
    x=binary(voters)
    if x.ndim!=4 or x.shape[1:]!=c.shape[1:] or len(x)<1:raise ValueError('expected voters [V,K,H,W]')
    if names is None or voter_names is None or set(identifiers(voter_names,len(x)))&set(ids):
        raise ValueError('target and voter IDs required and must be disjoint')
    return x

def counts(clean,perturbed,offsets=None,valid=None,names=None,*,lookup=None,voters=None,voter_names=None):
    """Return mergeable counts. Voters, if provided, must be separate clean detectors."""
    c,p,warp,v=prepare(clean,perturbed,offsets,lookup,valid)
    x=peer_set(c,names,voters,voter_names)
    if voters is None:
        vote=c.sum(axis=0,dtype=np.int64)
        get=lambda a:2*(vote-a)>(len(c)-1)
    else:
        z=2*x.sum(axis=0,dtype=np.int64)>len(x)
        get=lambda _:z
    out=[]
    for a,b in zip(c,p):
        y=get(a)
        out.append([tally(a,b,y,warp(y),v),tally(a,b,a,warp(a),v)])
    return np.array(out,dtype=np.int64)

def readout(x,names=None):
    return [dict(model=name,peers=score(peer),self=score(own))
            for name,(peer,own) in zip(identifiers(names,len(x)),x)]

def estimates(clean,perturbed,offsets=None,valid=None,names=None,*,lookup=None,voters=None,voter_names=None):
    return readout(counts(clean,perturbed,offsets,valid,names,lookup=lookup,
                          voters=voters,voter_names=voter_names),names)

def individual(clean,perturbed,offsets=None,valid=None,names=None,*,lookup=None,voters=None,voter_names=None):
    """Q22 alternative. Counts have shape [model, peer, 8], omitting the target."""
    c,p,warp,v=prepare(clean,perturbed,offsets,lookup,valid)
    x=peer_set(c,names,voters,voter_names)
    all_rows=[[] for a in c]
    for j,row in enumerate(x):
        t=warp(row)
        for i,(a,b) in enumerate(zip(c,p)):
            if voters is not None or i!=j:all_rows[i].append(tally(a,b,row,t,v))
    return np.array(all_rows,dtype=np.int64)

def median_readout(x,names=None):
    out=[]
    for name,rows in zip(identifiers(names,len(x)),x):
        values=[score(row)['share'] for row in rows]
        ok=[v for v in values if v is not None]
        good=2*len(ok)>len(rows)
        out.append(dict(model=name,median=dict(available=len(ok),total=len(rows),
            eligible=good,share=median(ok) if good else None)))
    return out

def from_npz(z,alternative=False):
    keys=['valid','names','offsets','lookup','voters','voter_names']
    options={k:z[k] for k in keys if k in z.files}
    if alternative:
        return median_readout(individual(z['clean'],z['perturbed'],**options),options.get('names'))
    return estimates(z['clean'],z['perturbed'],**options)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('input',type=Path)
    ap.add_argument('--out',type=Path)
    ap.add_argument('--median',action='store_true',help='Q22 alternative with strict majority availability')
    args=ap.parse_args()
    with np.load(args.input,allow_pickle=False) as z:
        report=from_npz(z,args.median)
    s=json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2)+'\n'
    if args.out:
        with args.out.open('x',encoding='utf-8') as f:f.write(s)
    else:print(s,end='')
