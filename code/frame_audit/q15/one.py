"""Recompute all seven conditions with single peers and canonicalized architecture names."""
import argparse,json,hashlib,zlib,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'q10'))
from transfer import SETS,CONDS,save,digest,assemble,sources,references,proxy_masks,pop,family
DS=SETS+['whu','bandon']

def canonical(name,diffusion=False):
    key=name.split(':')[0]
    if diffusion and key in ('drc','ddpmcd'):return 'diffusion'
    return dict(cf='cfnet',cfv6='changeformer',elgc='elgc',drc='diffregcd',ddpmcd='ddpmcd',ban='ban').get(key,family(name))

def references_for(models):
    x={}
    for i,m in enumerate(models):
        others=tuple(j for j in range(len(models)) if j!=i)
        x[i,'members']=others
        for j in others:x[i,'one_'+str(j)]=(j,)
        for strict in [False,True]:
            f=lambda j:canonical(models[j],strict)
            eligible=tuple(j for j in others if f(j)!=f(i))
            suffix='_strict' if strict else ''
            if not eligible:continue
            x[i,'family'+suffix]=eligible
            reps={}
            for j in sorted(eligible,key=lambda j:models[j]):reps.setdefault(f(j),j)
            x[i,'few'+suffix]=tuple(sorted(reps[u] for u in sorted(reps)[:3]))
    return x

def acc_several(c,p,y,t,mi,zi,v):
    # y and t are already restricted to the same support.
    a=np.empty((len(mi),8),'i8');a[:,0]=pop(v)
    a[:,1]=pop(c&v)[mi];a[:,2]=pop(p&v)[mi]
    a[:,3]=pop(y)[zi];a[:,4]=pop(t)[zi]
    for j in range(0,len(mi),48):
        sl=slice(j,j+48);lhs,rhs=mi[sl],zi[sl]
        cp,yp,tp,pp=c[lhs],y[rhs],t[rhs],p[lhs]
        a[sl,5]=pop(cp&yp);a[sl,6]=pop(pp&yp);a[sl,7]=pop(pp&tp)
    return a

def files_for(panel,d):
    files={}
    for key in ([d+'_old',d+'_new'] if d in ('levir','sysu') else [d]):
        z=json.loads((panel/(key+'.json')).read_text())
        for f in z['files']:
            if not f.endswith('.npz') or Path(f).stem.startswith('drcw:'):continue
            files[Path(f).stem]=Path(f.replace('.npz','.preds.npz'))
    assert len(files)>=2
    return dict(sorted(files.items()))

def run(root,d,panel,out):
    import run_conditions as rc
    files=files_for(panel,d);names=None;models=list(files);m=len(models)
    h={};digest_geo=hashlib.sha256()
    for i,fn in enumerate(files.values()):
        h[str(fn)]=digest(root/fn)
        with np.load(root/fn,allow_pickle=False) as z:
            if names is None:
                names=z['names'].tolist()
                clean=np.empty((m,len(names),8192),'u1')
                post=np.empty((m,len(names),len(CONDS),8192),'u1')
            assert tuple(z['conditions'])==CONDS and z['names'].tolist()==names and tuple(z['shape'])==(256,256)
            clean[i]=z['clean'];post[i]=z['p1']
    for name in ('scripts/nrcd_rescore.py','scripts/run_conditions.py'):h[name]=digest(root/name)
    rules=references_for(models);keys=sorted(rules);mi=np.array([i for i,_ in keys])
    counts=np.zeros((len(keys),len(CONDS),8),'i8')
    rng={k:np.random.default_rng([2026,zlib.crc32(k.encode())]) for k in CONDS}
    for no,(f,sl) in enumerate(sources(names)):
        a=assemble(clean[:,sl]);n=a.shape[-1]
        proxy,lookup=proxy_masks(rules,a)
        zi=np.array([lookup[u] for u in keys])
        cp=np.packbits(a.reshape(m,-1),axis=1)
        ids=np.arange(n*n,dtype='f4').reshape(n,n)
        for j,k in enumerate(CONDS):
            motion=rc.sample_cond(k,rng[k],n)
            v=rc.base.valid(motion)
            ix=rc.base.warp(ids,motion,nearest=True).astype('i4')
            assert ix.min()>=0 and ix.max()<n*n
            digest_geo.update(np.packbits(v).tobytes());digest_geo.update(ix.tobytes())
            y,t=references(proxy,ix,v)
            pp=np.packbits(assemble(post[:,sl,j]).reshape(m,-1),axis=1)
            counts[:,j]+=acc_several(cp,pp,y,t,mi,zi,np.packbits(v))
        if (no+1)%500==0:print(d,no+1,flush=True)
    path=out/(d+'.npz')
    with path.open('xb') as f:
        np.savez_compressed(f,models=models,conditions=CONDS,count=counts,mi=mi,method=[name for _,name in keys])
    return save(out/(d+'.json'),dict(files=h,geometry=digest_geo.hexdigest(),sha256=digest(path),
                      names_sha256=hashlib.sha256('\n'.join(names).encode()).hexdigest()))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['root','panel','out']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--datasets',nargs='+',choices=DS,default=DS)
    a=p.parse_args()
    sys.path.insert(0,str((a.root/'scripts').resolve()))
    import cv2,run_conditions as rc
    cv2.setNumThreads(1)
    assert Path(rc.__file__).resolve()==(a.root/'scripts/run_conditions.py').resolve()
    a.out.mkdir(parents=True)
    data={}
    for d in a.datasets:
        data[d]=run(a.root,d,a.panel,a.out)
        print(d,data[d],flush=True)
    print('sealed',save(a.out/'seal.json',data),flush=True)
