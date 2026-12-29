"""Q8. Estimate a reference sensitivity ratio using frozen *predictions* only.
Does not read masks or open any counts, score arrays, or semantic annotations.
Needs E0 compressed centre predictions (224 pixels) for clean and crop8.
"""
from pathlib import Path
from fractions import Fraction as Q
from collections import defaultdict
import numpy as np
import argparse,json,hashlib,zlib

DOMAINS=('bandon','clcd','dsifn','egy','gvlm','jl1','levir','second','sysu')

def family(s):
    t=s.split(':')[-1].lower()
    if t.startswith(('fc-','fc_','siamudiff')):return 'fc'
    for k in ['bit','changeformer','changer','lightcdnet']:
        if t.startswith(k):return k
    return t

def keep(d,m):
    return not (m in ('A2Net','DMINet','ICIFNet') or
          (d=='levir' and m.startswith(('oc:fc_','oc:stanet_pam'))) or
          (d=='jl1' and m in ('jl1:LightCDNet','jl1:TinyCD','jl1:Changer-mit-b1')) or
          (d=='bandon' and m=='ban:mit-b0'))

def views(a,dirs,dense=False):
    """Common 208² field. One byte of horizontal context equals the 8-pixel probe."""
    stride=8 if dense else 1
    orig=a[:,8:-8,stride:-stride]
    t=np.empty_like(orig)
    assert len(dirs)==len(orig) and np.all((0<=dirs)&(dirs<4))
    for k,(x,y) in enumerate([(stride,0),(-stride,0),(0,8),(0,-8)]):
        mask=dirs==k
        t[mask]=a[mask,8-y:216-y,stride-x:27*stride-x]
    return orig,t

def pop(x):
    if hasattr(np,'bitwise_count'):return int(np.bitwise_count(x).sum(dtype='i8'))
    return int(np.unpackbits(x).sum(dtype='i8'))

def statistics(c,p,y,t,count=1,dense=False):
    def sp(a):return int(a.sum(dtype='i8'))
    if dense:
        u,v=np.unpackbits(c,axis=-1),np.unpackbits(p,axis=-1)
        z=(sp(y),sp(t),sp(u*y),sp(v*y),sp(v*t))
    else:z=(pop(y),pop(t),pop(c&y),pop(p&y),pop(p&t))
    return np.array([8*c.size*count,pop(c)*count,pop(p)*count,*z],dtype='i8')

def summarize(values):
    n,c,p,y,t,a,b,e=map(int,values)
    assert 0<=a<=min(c,y)<=n and 0<=b<=min(y,p)<=n and 0<=e<=min(p,t)<=n
    j=lambda i,u:Q(i,u) if u else Q(0)
    clean=j(a,c+y-a);fix=j(b,p+y-b);follow=j(e,p+t-e)
    loss=clean-fix
    base=(n*a-c*y)-(n*b-p*y)
    gain=(n*e-p*t)-(n*b-p*y)
    return dict(clean=float(100*clean),fixed=float(100*fix),follow=float(100*follow),loss=float(100*loss),
        eligible=bool(loss>=Q(3,100)),share=float((follow-fix)/loss) if loss>=Q(3,100) else None,
        cov_share=float(Q(gain,base)) if base>0 else None)

def load_predictions(root,panel,d):
    names=dirs=None
    source=json.loads((panel/(d+'.json')).read_text())['models']
    models=sorted(source)
    for i,m in enumerate(models):
        filename=root/'e0'/('e0_'+d+'_'+m.replace(':','__')+'.npz')
        # Verify identity without unpacking the arrays of reference scores.
        h=hashlib.sha256()
        with filename.open('rb') as stream:
            for block in iter(lambda:stream.read(1<<20),b''):h.update(block)
        assert h.hexdigest()==source[m]
        with np.load(filename,allow_pickle=False) as z:
            assert list(z['sides'])==['post','pre'] and list(z['ds_'])==[4,8,16]
            if i==0:
                names=z['names'];dirs=z['dirs'][:,1]
                assert np.array_equal(dirs,np.random.default_rng([2026,zlib.crc32(b'E0:8')]).integers(0,4,len(names)))
                pred=np.empty((len(models),3,len(names),224,28),'u1')
            assert np.array_equal(z['dirs'][:,1],dirs) and np.array_equal(z['names'],names)
            pred[i,0]=z['pk_clean'].reshape(-1,224,28)
            pred[i,1:]=z['pk_crop8'].transpose(1,0,2).reshape(2,-1,224,28)
    return names,dirs,models,pred

def extract(d,models,pred,dirs,block=32):
    size=len(models);totals=defaultdict(lambda:np.zeros(8,'i8'))
    valid=[k for k,m in enumerate(models) if keep(d,m)]
    for start in range(0,len(dirs),block):
        v=slice(start,start+block); ds=dirs[v];a=pred[:,0,v]
        bits=np.unpackbits(a,axis=-1)
        allvotes=bits.sum(0,dtype='u1')
        subvotes=bits[valid].sum(0,dtype='u1') if valid else None
        for i,m in enumerate(models):
            c,t=views(a[i],ds)
            variants=[('self',c,t,1,False)]
            if size>=3:
                other=allvotes-bits[i]
                variants.append(('soft',*views(other,ds,True),size-1,True))
                major=np.packbits(2*other>size-1,axis=2)
                variants.append(('peers',*views(major,ds),1,False))
                peers=[k for k,r in enumerate(models) if family(r)!=family(m)]
                if peers:
                    y=major if len(peers)==size-1 else np.packbits(2*bits[peers].sum(0,dtype='u1')>len(peers),axis=2)
                    variants.append(('family',*views(y,ds),1,False))
                if len(valid)>=3 and i in valid:
                    y=np.packbits(2*(subvotes-bits[i])>len(valid)-1,axis=2)
                    variants.append(('clean_panel',*views(y,ds),1,False))
            for si,side in enumerate(['post','pre']):
                p=pred[i,1+si,v,8:-8,1:-1]
                for meth,z,u,scale,dense in variants:
                    totals[(m,side,meth)]+=statistics(c,p,z,u,scale,dense)
    return [dict(dataset=d,model=m,side=s,method=k,counts=x.tolist(),**summarize(x)) for (m,s,k),x in sorted(totals.items())]

def save(path,records):
    with path.open('x') as fp:json.dump(records,fp,indent=1,sort_keys=True,allow_nan=False)
    return hashlib.sha256(path.read_bytes()).hexdigest()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('root','panel','out'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True)
    seal={}
    for d in DOMAINS:
        names,dirs,models,pred=load_predictions(a.root,a.panel,d)
        rows=extract(d,models,pred,dirs)
        del pred
        seal[d]=save(a.out/(d+'.json'),rows)
        print(d,len(rows),seal[d],flush=True)
    print('sealed',save(a.out/'seal.json',seal),flush=True)
