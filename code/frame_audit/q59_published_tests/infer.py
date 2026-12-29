"""One card; disk-backed inputs. Retain raw predictions for independent CPU scoring."""
import os,sys,hashlib,json,time,zlib,datetime,random
from pathlib import Path
import numpy as np
from PIL import Image
from geometry import F,transform,crops,stack,pub
W=Path(os.environ['WORK'])
O=Path(os.environ['OUT'])
B=Path(os.getenv('BACK','/mnt/backup'))
def gate(ok,why):
    if not ok:
        (O/'STOP').write_text(str(why))
        raise RuntimeError(why)
def protocol(ds):
    return {'levir':['CARGO_3','CAD','PINF_8'],'sysu':['PINF_8','PINF_2','PINF_4'],'levirplus':[4,8,16]}[ds]
def stamp():
    now=datetime.datetime.now(datetime.timezone.utc)
    gate(now>datetime.datetime.fromisoformat('2026-12-24T08:44:36+00:00'),'pre-registration')
    return now.isoformat()
def names(ds):
    files=sorted(p.name for p in (W/(ds+'_test')/'A').glob('*.png') if not p.name.startswith('._'))
    if ds=='levirplus':
        assert files==(W/'verified').read_text().splitlines() and 328<=len(files)<=348
    else:assert len(files)=={'levir':128,'sysu':4000}[ds]
    return files
def read(ds,n):
    return [np.asarray(Image.open(W/(ds+'_test')/c/n).convert('RGB' if c!='label' else 'L')) for c in ('A','B','label')]
def directions(n,d):
    return np.random.default_rng([2026,zlib.crc32(f'E0:{d}'.encode())]).integers(0,4,n)
def window(x,d,dirs):
    out=np.empty((len(x),224,224,*x.shape[3:]),x.dtype)
    for j,(dx,dy) in enumerate([(d,0),(-d,0),(0,d),(0,-d)]):
        ix=dirs==j
        out[ix]=x[ix,16-dy:240-dy,16-dx:240-dx]
    return out
def stage(ds):
    files=names(ds)
    k=1 if ds=='sysu' else 16
    n=len(files)*k
    dest=W/ds
    dest.mkdir(exist_ok=True)
    transforms=protocol(ds)
    keys=['clean',*transforms]+(['crop'] if ds=='levir' else [])
    buf={p:np.lib.format.open_memmap(dest/f'{p}.npy',mode='w+',shape=(n,2,256,256,3),dtype='u1')
         for p in keys if type(p)==str}
    y=np.empty((n,256,256),bool)
    for i,name in enumerate(files):
        a,b,label=read(ds,name)
        sl=slice(i*k,(i+1)*k)
        y[sl]=stack(label>127)
        valid_by_protocol={}
        for j,x in enumerate((a,b)):
            buf['clean'][sl,j]=stack(x)
            if ds=='levir':buf['crop'][sl,j]=crops(x)
            for p in transforms:
                if type(p)!=str:continue
                tx,v=transform(p,i,x)
                buf[p][sl,j]=tx if p=='CARGO_3' else stack(tx)
                if not j:valid_by_protocol[p]=v.copy()
                else:gate(np.array_equal(v,valid_by_protocol[p]),(p,i,'valid'))
    np.save(dest/'Y.npy',y)
    if ds=='levirplus':
        np.savez_compressed(O/'plus_labels.npz',names=files,y=np.packbits(y.reshape(n,-1),axis=-1))
    else:
        with np.load(B/'results/b1b3'/ds/'BIT.npz') as z:
            gate(z['names'].tolist()==[f'{name}#{i}' for name in files for i in range(k)],'tile order')
            counts=z['counts'][:,0,0].astype('i8')
            gate(np.array_equal(counts[:,0]+counts[:,2],y.sum((1,2))),ds+' labels')
    print('STAGED',ds,n)
def load_net(ds,m):
    import torch,predictors
    base=pub.base
    base.UCD=B/'code/UCD'
    base.WEIGHTS=B/('weights_sysu' if ds=='sysu' else 'weights')
    predictors.HOME=B
    predictors.NEWW=B/'new_weights'
    predictors.OPENCD=B/'newcode/open-cd'
    predictors.install(base)
    torch.manual_seed(2026);np.random.seed(2026);random.seed(2026)
    net,digest,norm,_=base.build(m,torch.device('cuda'))
    assert not norm
    print('WEIGHT',m,digest)
    @torch.inference_mode()
    def predict(a,b):
        x,y=[torch.from_numpy(np.array(t,copy=True,order='C')).permute(0,3,1,2).float().div_(255).cuda() for t in (a,b)]
        v=net(x,y)['main_predictions']
        return ((v[:,0]>.5) if v.shape[1]==1 else (v.argmax(1)==1)).cpu().numpy()
    return predict,digest
def run(ds,m):
    import torch
    files=names(ds)
    predict,h=load_net(ds,m)
    def readmap(k):return np.load(W/ds/f'{k}.npy',mmap_mode='r')
    X=readmap('clean')
    Y=readmap('Y')
    n=len(X)
    plus=ds=='levirplus'
    size=224 if plus else 256
    def forward(p,pre=False,identity=False):
        clean=readmap('crop') if p in ('CARGO_3','crop') else X
        other=readmap(p) if isinstance(p,str) and p not in ('clean','crop') else clean
        dirs=directions(n,p) if plus else None
        batch=8 if 'stanet' in m or m.startswith('cf:') else 16
        out=np.empty((n,size*size//8),'u1')
        for i in range(0,n,batch):
            s=slice(i,i+batch)
            a,b=clean[s,0],clean[s,1]
            if plus:
                a=window(a,p if pre else 0,dirs[s])
                b=window(b,0 if pre else p,dirs[s])
            elif pre:a=other[s,0]
            else:b=other[s,1]
            pred=predict(a,b)
            if identity and i==0:
                for earlier in (False,True):
                    aa,bb=(np.copy(a),b) if earlier else (a,np.copy(b))
                    gate(np.array_equal(pred,predict(aa,bb)),(m,'identity',earlier))
            out[s]=np.packbits(pred.reshape(len(pred),-1),axis=1)
        return out
    clean=forward(0 if plus else 'clean',identity=True)
    t=f=0
    for i in range(0,n,64):
        mask=np.unpackbits(clean[i:i+64],axis=-1).reshape(-1,size,size).astype(bool)
        y=Y[i:i+64,16:240,16:240] if plus else Y[i:i+64]
        t+=int(np.count_nonzero(mask&y));f+=int(np.count_nonzero(mask|y))
    score=100*t/f
    print('CLEAN',ds,m,score)
    if not plus:
        folder='b1b3_new' if ':' in m else 'b1b3'
        path=B/'results'/folder/ds/(m+'.npz')
        with np.load(path) as z:
            c=z['counts'][:,0,list(z['slots']).index('clean_full')].sum(0,dtype='i8')
        ref=100*c[0]/c.sum()
        print('REFERENCE',ref)
        gate(abs(score-ref)<=.3,(ds,m,'clean',score,ref))
    record=dict(names=files,model=m,digest=h,clean=clean,score=score)
    if ds=='levir':record['crop']=forward('crop')
    for p in protocol(ds):
        print(stamp(),'INFER',ds,m,p)
        for pre,side in enumerate(['post','pre']):record[f'{p}_{side}']=forward(p,pre)
    target=O/'masks'/ds/(m.replace(':','__')+'.npz')
    target.parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(target.with_suffix('.part.npz'),**record)
    target.with_suffix('.part.npz').replace(target)
    print(stamp(),'DONE',ds,m)
if __name__=='__main__':
    sys.path.insert(0,str(F.parent/'analysis_20261211'))
    print(stamp(),sys.argv[1:])
    if sys.argv[1]=='stage':stage(sys.argv[2])
    elif sys.argv[1]=='run':run(*sys.argv[2:])
