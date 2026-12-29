"""Paired source-image bootstrap for Q10 and Q13, allowing eligibility to change."""
import argparse,csv,hashlib,json
from fractions import Fraction
from pathlib import Path
import numpy as np
from cells import SETS,CONDS,METHODS,check_sum,digest

def div(a,b):
    return np.divide(a,b,where=b!=0,out=np.full_like(a,np.nan,dtype=float))

def ratios(x):
    # Rows are sums of integer counts. Use exact fractions to disambiguate machine-level ties.
    _,c,p,y,t,a,b,e=np.moveaxis(x.astype('f8',copy=False),-1,0)
    u,w,h=np.maximum(c+y-a,1.),np.maximum(p+y-b,1.),np.maximum(p+t-e,1.)
    den=a/u-b/w
    s=np.divide(e/h-b/w,den,where=den>0,out=np.zeros_like(den))
    good=den>=.03
    pos=den>0
    edge=(np.abs(den-.03)<1e-12)|((np.abs(den)<1e-12)&((a!=b)|(u!=w))&((a>0)|(b>0)))
    for index in zip(*np.nonzero(edge)):
        f=Fraction(int(b[index]),int(w[index]))
        diff=Fraction(int(a[index]),int(u[index]))-f
        good[index]=diff>=Fraction(3,100);pos[index]=diff>0
        s[index]=float((Fraction(int(e[index]),int(h[index]))-f)/diff) if pos[index] else 0.
    return s,good,pos

def metrics(s,g,p,fixed):
    # Input [draw, checkpoint x condition, reference]. Keep draws paired across methods.
    true,peer,own=np.moveaxis(s,-1,0)
    t,q,u=np.moveaxis(g,-1,0)
    ok=t&q;common=ok&u
    cnt=lambda v:v.sum(1)
    avg=lambda val,mask:div(np.where(mask,val,0.).sum(1),cnt(mask))
    err=np.abs(peer-true);a=np.abs(own-true);b=np.abs(true-.5)
    f=np.broadcast_to(fixed[None,:],ok.shape)
    active=(~f|p.all(-1)).all(1)
    stable=lambda z:np.where(active,avg(z,f),np.nan)
    return dict(mae=avg(err,ok),coverage=div(cnt(ok),cnt(t)),sent=cnt(q),bad=cnt(q&~t),
                paired=avg(err,common),self_mae=avg(a,common),constant=avg(b,common),
                delta_self=avg(err-a,common),delta_half=avg(err-b,common),
                fixed_mae=stable(err),fixed_delta_self=stable(err-a),fixed_delta_half=stable(err-b),
                below=(f&~g.all(-1)).any(1).astype(float),invalid=(~active).astype(float))

def combine(parts):
    out={}
    for key in parts[0]:
        z=np.stack([x[key] for x in parts])
        if key in ('sent','bad'):out[key]=z.sum(0)
        elif key in ('below','invalid'):out[key]=z.max(0)
        else:out[key]=z.mean(0) # no nanmean: no silent domain removal
    out['bad_fraction']=div(out['bad'],out['sent'])
    return out

def simulate(x,seed,reps=20000,chunk=128,training=False):
    subsets={'j2':slice(None)} if training else {'shift':slice(3,None),'warp':slice(0,3)}
    g=len(x)
    assert x.shape[1]==7 and x.shape[-2:]==(3,8) and int(x.max())*g<2**53
    raw=x.sum(0,keepdims=True,dtype='i8')
    local={}
    def add(i,y):
        values=ratios(y)
        for key,sub in subsets.items():
            z=[v[:,sub].reshape(len(y),-1,3) for v in values]
            if i==0:
                fixed[key]=z[1][0].all(-1)
                assert fixed[key].any()
            a=metrics(*z,fixed[key])
            if i==0:local[key]={field:np.empty(reps+1) for field in a}
            for field,val in a.items():local[key][field][i:i+len(y)]=val
    fixed={}
    add(0,raw)
    rng=np.random.default_rng(seed)
    xx=np.ascontiguousarray(x.reshape(g,-1),dtype='f8')
    dig=hashlib.sha256()
    for start in range(0,reps,chunk):
        n=min(chunk,reps-start)
        ids=rng.integers(0,g,size=(n,g),dtype=np.int64)
        dig.update(ids.astype('<i8',copy=False).tobytes())
        ids+=np.arange(n,dtype='i8')[:,None]*g
        freq=np.bincount(ids.ravel(),minlength=n*g).reshape(n,g).astype('f8')
        totals=(freq@xx).reshape(n,*x.shape[1:])
        add(start+1,totals)
    return local,dig.hexdigest()

def interval(draws):
    samples=draws[np.isfinite(draws)]
    length=len(samples);enough=length*20>=len(draws)*19
    lo,hi=np.quantile(samples,[.025,.975]) if enough else (None,None)
    return dict(valid=length,enough=bool(enough),low=lo,high=hi)

def main(source,q10,q13,out,reps):
    groups={'shift':[],'warp':[],'j2':[]}
    data={};ds=SETS+['j2']
    seeds=np.random.SeedSequence(2026).spawn(len(ds))
    for d,seed in zip(ds,seeds):
        file=source/(d+'.npz')
        meta=json.loads((source/(d+'.json')).read_text())
        assert digest(file)==meta['sha256']
        panel=q13 if d=='j2' else q10
        rows=[]
        for folder in ['sealed','results/truth']:
            p=panel/folder/(d+'.json')
            r=json.loads(p.read_text())
            assert r['geometry']==meta['geometry']
            rows+=r['rows']
        with np.load(file,allow_pickle=False) as z:
            x=z['count']
            assert z['methods'].tolist()==list(METHODS) and z['conditions'].tolist()==list(CONDS)
            assert len(x)==meta['clusters']
            check_sum(x,z['models'].tolist(),rows)
        local,h=simulate(x,seed,reps,training=d=='j2')
        data[d]=dict(clusters=len(x),sources=meta['sources'],draw_hash=h)
        for k,v in local.items():groups[k].append(v)
        print(d,len(x),flush=True)
    out.mkdir(parents=True)
    reports=[];gates=[];diagnostics={}
    for key,parts in groups.items():
        x=combine(parts)
        frozen=json.loads(((q13 if key=='j2' else q10)/'results/out/decision.json').read_text())
        target=frozen['j2'] if key=='j2' else next(b for b in frozen['primary'] if b['group']==key)
        for field in ('mae','coverage','self_mae','bad_fraction','constant','paired'):
            k={'paired':'joint','constant':'constant'} if key!='j2' else {'bad_fraction':'false_fraction'}
            if field=='constant' and key=='j2':continue
            assert abs(x[field][0]-target[k.get(field,field)])<=1e-8,(key,field)
        diagnostics[key]={k:int(x[k][1:].sum()) for k in ['below','invalid']}
        for field,y in x.items():
            if field in ('sent','bad','below','invalid'):continue
            ci=interval(y[1:])
            reports.append(dict(group=key,statistic=field,point=y[0],**ci))
            if field in ('delta_self','delta_half'):gates.append(bool(ci['enough'] and ci['high']<0))
    assert len(gates)==6
    with (out/'intervals.tsv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=reports[0],delimiter='\t',lineterminator='\n')
        w.writeheader();w.writerows(reports)
    record=dict(reps=reps,seed=2026,groups=data,fixed_any=diagnostics,passed=all(gates))
    (out/'decision.json').write_text(json.dumps(record,sort_keys=True,indent=1,allow_nan=False)+'\n')
    print('Q17',all(gates))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['source','q10','q13','out']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--reps',type=int,default=20000)
    main(**vars(p.parse_args()))
