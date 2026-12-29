"""Q17. Recover cluster sufficient statistics for *fixed* Q10 and Q13 estimators."""
from pathlib import Path
import argparse,json,sys,hashlib,zlib
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'q13'))
import transfer13 as j2
from transfer import SETS,CONDS,sources,load,assemble,accumulate,digest,references,save
METHODS=('truth','peers','self')

def grouped_sum(a,grp):
    g=len(set(grp))
    if len(grp)!=len(a) or min(grp)!=0 or max(grp)!=g-1:raise ValueError('groups')
    y=np.zeros((g,*a.shape[1:]),'i8')
    np.add.at(y,grp,a)
    assert np.array_equal(y.sum(0),a.sum(0))
    return y

def check_sum(grouped,models,rows):
    expected={(r.get('cond',r.get('condition')),r['model'],r['method']):r['counts'] for r in rows}
    ref=np.array([[[expected[k,m,q] for q in METHODS] for m in models] for k in CONDS])
    np.testing.assert_array_equal(grouped.sum(0),ref)

def clusters(root,ds,names):
    if ds!='egy':return np.arange(len(names)),None
    path=next(root/d/'original_names.json' for d in ['egy_test','conv_egy'] if (root/d/'original_names.json').exists())
    raw=json.loads(path.read_text())
    def block(key):
        city,row,col=Path(raw[int(Path(key).stem.split('_')[1])]).stem.rsplit('_',2)
        return str((city,int(row)//4,int(col)//4))
    uniq,idx=np.unique([block(k) for k in names],return_inverse=True)
    assert len(uniq)==390
    return idx.reshape(-1),digest(path)

def extract(root,panel,ds,q10,q13,out):
    from PIL import Image
    import run_conditions as rc
    external=ds=='j2';folder=q13 if external else q10
    prev=json.loads((folder/'sealed'/(ds+'.json')).read_text())
    truth=json.loads((folder/'results/truth'/(ds+'.json')).read_text())
    d='levir' if external else ds
    if external:
        job=j2.jobs()[0];models=j2.targets(job)
        files,names,c,p=j2.raw(root,job,CONDS,False)
    else:
        models,names,c,p,files=load(root,panel,d)
    for k in ('scripts/run_conditions.py','scripts/nrcd_rescore.py'):files[k]=digest(root/k)
    hkey='files' if external else 'hashes'
    assert files==prev[hkey]==truth[hkey] and models==prev['models']==truth['models']
    groups=list(sources(names))
    group,blockhash=clusters(root,d,[k for k,_ in groups])
    m=len(models);idx=np.arange(m)
    values=np.empty((len(groups),len(CONDS),m,3,8),'i8')
    rng={k:np.random.default_rng([2026,zlib.crc32(k.encode())]) for k in CONDS}
    geo=hashlib.sha256();labels=hashlib.sha256()
    for no,(name,sl) in enumerate(groups):
        a=assemble(c[:,sl])
        if external:
            others,ii=j2.masks(a,True);a=a[3:]
        else:
            others=(2*(a.sum(0,keepdims=True,dtype='i4')-a)>m-1).astype('u1');ii=idx
        n=a.shape[1]
        f=root/(d+'_test')/'label'/name
        labels.update(name.encode()+b'\0'+bytes.fromhex(digest(f)))
        with Image.open(f) as im:target=(np.asarray(im.convert('L'))>127).astype('u1')
        zz=np.concatenate([target[None],others,a])
        mi=np.repeat(idx,3);zi=np.column_stack([np.zeros_like(idx),ii+1,idx+1+len(others)]).ravel()
        cp=np.packbits(a.reshape(m,-1),axis=1)
        ids=np.arange(n*n,dtype='f4').reshape(n,n)
        for j,k in enumerate(CONDS):
            motion=rc.sample_cond(k,rng[k],n)
            v=rc.base.valid(motion)
            ix=rc.base.warp(ids,motion,nearest=True).astype('i4')
            geo.update(np.packbits(v).tobytes());geo.update(ix.tobytes())
            y,t=references(zz,ix,v)
            pp=np.packbits(assemble(p[:,sl,j]).reshape(m,-1),axis=1)
            values[no,j]=accumulate(cp,pp,y,t,mi,zi,np.packbits(v)).reshape(m,3,8)
        if (no+1)%500==0:print(ds,no+1,flush=True)
    assert geo.hexdigest()==prev['geometry']==truth['geometry']
    assert labels.hexdigest()==truth['label_digest' if external else 'label_hash']
    x=grouped_sum(values,group)
    check_sum(x,models,prev['rows']+truth['rows'])
    path=out/(ds+'.npz')
    assert x.min()>=0 and x.max()<2**32
    with path.open('xb') as f:
        np.savez_compressed(f,count=x.astype('u4'),models=models,conditions=CONDS,methods=METHODS)
    return dict(sources=len(groups),clusters=len(x),models=m,block_file=blockhash,geometry=geo.hexdigest(),
                labels=labels.hexdigest(),sha256=digest(path))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('root','panel','q10','q13','out'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--datasets',nargs='+',default=SETS+['j2'],choices=SETS+['j2'])
    a=p.parse_args()
    sys.path.insert(0,str((a.root/'scripts').resolve()))
    import run_conditions as rc,cv2
    assert Path(rc.__file__).resolve()==(a.root/'scripts/run_conditions.py').resolve()
    cv2.setNumThreads(1)
    a.out.mkdir(parents=True)
    for ds in a.datasets:
        info=extract(a.root,a.panel,ds,a.q10,a.q13,a.out)
        save(a.out/(ds+'.json'),info)
        print('matched',ds,info['clusters'],flush=True)
