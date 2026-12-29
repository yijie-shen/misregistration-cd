"""Q13. A disjoint three-model voter for the intervention study, plus fresh R2 draws."""
import argparse,hashlib,json,sys,zlib
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'q10'))
from transfer import sources,assemble,references,digest,accumulate,CONDS,pop,save
from proxy import summarize
VOTERS=['ChangeFormer','RDPNet','SiamUDiff']
MODELS=['BIT','ChangeFormer','DMINet','RDPNet','A2Net','ICIFNet','SiamUDiff']
def jobs():
    # Q13b. The snapshot has only BIT for EGY 2028. No imputation.
    return [('levir',2026,True)]+[(d,s,False) for d in ('levir','egy') for s in (2027,2028,2029) if (d,s)!=('egy',2028)]
def targets(job):
    if not job[2]:return MODELS[:]
    return [f'{m}_{k}_s{s}' for m in ('BIT','A2Net') for k in ('NABF' if m=='BIT' else 'NAB') for s in (2026,2027,2028)]
def masks(a,j2):
    if j2:
        return (a[:3].sum(0,keepdims=True)>=2).astype('u1'),np.zeros(len(a)-3,'i4')
    assert len(a)==7
    return (a.sum(0,keepdims=True)-a>3).astype('u1'),np.arange(7)
def paths(root,job):
    d,s,j2=job
    if j2:return ([root/'results'/'b1b3'/'levir'/m for m in VOTERS]+
            [root/'j2'/'runs'/key/'b1b3'/key.split('_')[0] for key in targets(job)])
    return [root/'results'/'b1b3_seeds'/f'{d}_s{s}'/m for m in MODELS]
def tag(job):return 'j2' if job[2] else job[0]+'_s'+str(job[1])
def raw(root,job,conds,truth):
    d,s,j=job;files={};stack=[];post=[];names=None
    for i,path in enumerate(paths(root,job)):
        file=path.with_suffix('.preds.npz')
        files[str(file.relative_to(root))]=digest(file)
        with np.load(file,allow_pickle=False) as z:
            if names is None:names=z['names'].tolist()
            assert tuple(z['conditions'])==conds and z['names'].tolist()==names and tuple(z['shape'])==(256,256)
            stack.append(z['clean'])
            if i>=3*int(j):post.append(z['p1'])
    return files,names,np.stack(stack),np.stack(post)
def runjob(root,out,job,prev):
    import run_conditions as rc
    d,s,j2=job;truth=prev is not None
    conds=CONDS if j2 else ('RR','T:8')
    files,names,c,p=raw(root,job,conds,truth)
    models=targets(job)
    for k in ('scripts/run_conditions.py','scripts/nrcd_rescore.py'):files[k]=digest(root/k)
    if truth:
        assert files==prev['files']
        from PIL import Image
    rng={k:np.random.default_rng([s,zlib.crc32(k.encode())]) for k in conds}
    mi=np.arange(len(models))
    dg=hashlib.sha256();source=hashlib.sha256()
    totals=np.zeros((1 if truth else 2,len(conds),len(mi),8),'i8')
    for no,(key,sl) in enumerate(sources(names)):
        a=assemble(c[:,sl]);n=a.shape[-1]
        if truth:
            file=root/(d+'_test')/'label'/key
            source.update(key.encode()+b'\0'+bytes.fromhex(digest(file)))
            with Image.open(file) as im:z=(np.asarray(im.convert('L'))>127).astype('u1')[None]
            assert z.shape==(1,n,n)
            zi=np.zeros(len(mi),'i4')
        else:
            z,zi=masks(a,j2)
            zi=np.r_[zi,len(z)+mi]
            z=np.concatenate([z,a[3*int(j2):]])
        pack=np.packbits(a[3*int(j2):].reshape(len(mi),-1),axis=-1)
        ids=np.arange(n*n,dtype='f4').reshape(n,n)
        for j,k in enumerate(conds):
            motion=rc.sample_cond(k,rng[k],n)
            v=rc.base.valid(motion)
            ix=rc.base.warp(ids,motion,nearest=True).astype('i4')
            assert ix.min()>=0 and ix.max()<n*n
            dg.update(np.packbits(v).tobytes());dg.update(ix.tobytes())
            y,t=references(z,ix,v)
            if no<2:
                assert np.array_equal(t[0],np.packbits((rc.base.warp(z[0],motion,nearest=True)>0)&v))
            post=np.packbits(assemble(p[:,sl,j]).reshape(len(mi),-1),axis=-1)
            totals[:,j]+=accumulate(pack,post,y,t,np.tile(mi,len(totals)),zi,np.packbits(v)).reshape(len(totals),len(mi),8)
    if truth:assert prev['geometry']==dg.hexdigest()
    extra={};rows=[]
    for i,m in enumerate(models):
        if truth:
            path=paths(root,job)[i+3*int(j2)].with_suffix('.npz')
            extra[str(path.relative_to(root))]=digest(path)
            with np.load(path,allow_pickle=False) as z:
                assert tuple(z['conditions'])==conds and z['names'].tolist()==names
                ix=[z['slots'].tolist().index(k) for k in ['clean_V','P1_V','P3_V']]
                expected=z['counts'].astype('i8')[:,:,ix].sum(0)
        for j,k in enumerate(conds):
            for h,method in enumerate(['truth'] if truth else ['peers','self']):
                a=totals[h,j,i];r=dict(model=m,condition=k,method=method,counts=a.tolist())
                if truth:
                    n,c0,p0,f,u,t1,t2,t3=map(int,a)
                    calc=np.array([[t1,c0-t1,f-t1],[t2,p0-t2,f-t2],[t3,p0-t3,u-t3]])
                    r.update(archived=expected[j].tolist(),match=bool(np.array_equal(expected[j],calc)))
                rows.append(r)
    result=dict(job=tag(job),models=models,conditions=conds,files=files,geometry=dg.hexdigest(),rows=rows)
    if truth:result.update(label_digest=source.hexdigest(),archive=extra)
    return save(out/(tag(job)+'.json'),result)
def verify(folder,h):
    assert digest(folder/'seal.json')==h
    ledger=json.loads((folder/'seal.json').read_text())
    assert set(ledger)==set(map(tag,jobs()))
    for k,v in ledger.items():assert digest(folder/(k+'.json'))==v
if __name__=='__main__':
    import cv2
    cv2.setNumThreads(1)
    ap=argparse.ArgumentParser()
    for a in ('root','out'):ap.add_argument('--'+a,type=Path,required=True)
    ap.add_argument('--prior',type=Path);ap.add_argument('--seal')
    ap.add_argument('--resume',type=Path,help='only a previously isolated, partial, prediction-only directory')
    a=ap.parse_args()
    if a.prior:verify(a.prior,a.seal)
    sys.path.insert(0,str((a.root/'scripts').resolve()))
    import run_conditions as rc
    assert Path(rc.__file__).resolve()==(a.root/'scripts/run_conditions.py').resolve()
    a.out.mkdir(parents=True)
    seal={}
    for job in jobs():
        if a.resume and (a.resume/(tag(job)+'.json')).is_file():
            assert not a.prior
            src=a.resume/(tag(job)+'.json')
            old=json.loads(src.read_text())
            assert old['job']==tag(job) and old['models']==targets(job) and 'label_digest' not in old
            assert len(old['rows'])==len(old['conditions'])*len(old['models'])*2
            assert set(k['method'] for k in old['rows'])=={'peers','self'}
            with (a.out/src.name).open('xb') as f:f.write(src.read_bytes())
            seal[tag(job)]=digest(src)
            assert digest(a.out/src.name)==seal[tag(job)]
            continue
        prev=json.loads((a.prior/(tag(job)+'.json')).read_text()) if a.prior else None
        seal[tag(job)]=runjob(a.root,a.out,job,prev)
        print(tag(job),seal[tag(job)],flush=True)
    print('sealed',save(a.out/'seal.json',seal),flush=True)
