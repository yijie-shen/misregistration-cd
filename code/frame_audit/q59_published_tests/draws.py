"""20 CPU-only replays of the transported clean maps. No predictions on perturbed inputs."""
import csv,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from geometry import F,crops,whole,transform,pub
import numpy as np

D=Path(__file__).resolve().parent
def run(keys,files,out):
    arrays=[]
    for m,f in zip(keys,files):
        with np.load(f) as z:
            arrays.append(z['clean'])
            names=list(dict.fromkeys(x.split('#')[0] for x in z['names']))
            assert z['names'].tolist()==[n+'#'+str(i) for n in names for i in range(16)]
    assert len(names)==128
    # Encode seven predictions plus the label in each byte. NN remapping preserves every bit.
    def one(i):
        y=pub.label('levir',names[i])
        x=y.astype('u1')*128
        for j,a in enumerate(arrays):
            x|=whole(np.unpackbits(a[16*i:16*i+16],axis=1)).astype('u1')<<j
        c=crops(x)
        z=np.zeros((2,20,len(keys),2,2),'i8')
        for q,p in enumerate(['CARGO_3','CAD']):
            clean=c if q==0 else x
            for rep in range(20):
                t,v=transform(p,i,x,rep,True)
                for k,map_ in enumerate([clean,t]):
                    code=(map_&127)|(clean&128)
                    h=np.bincount(code[v],minlength=256)
                    z[q,rep,:,k,0]=bits@h[128:]
                    z[q,rep,:,k,1]=bits@h[:128]+h[128:].sum()
        return z
    bits=((np.arange(128)[None,:]>>np.arange(len(keys))[:,None])&1)
    with ThreadPoolExecutor(5) as pool:
        v=np.stack(list(pool.map(one,range(128))),3)
    np.savez_compressed(out,counts=v,names=names,models=keys,settings=['CARGO_3','CAD'],keys=['C_Y','TC_Y'])
    return v

if __name__=='__main__':
    source=Path(sys.argv[1])
    out=Path(sys.argv[2])
    models=(D/'levir.txt').read_text().splitlines()
    for g in range(3):
        keys=models[7*g:7*g+7]
        files=[(pub.H/'results/b1b3/levir'/(m+'.preds.npz') if g==0 else source/('levir_'+m.replace(':','__')+'.npz')) for m in keys]
        if not all(f.exists() for f in files): continue
        path=out/f'draws_{g}.npz'
        if not path.exists():run(keys,files,path)
        z=np.load(path)
        a=z['counts'].sum(3)
        j=100.*a[...,0]/a[...,1]
        r=j[...,1]/j[...,0]
        if not g:
            for t in csv.DictReader((F/'q56_blind/out/cargo_region.tsv').open(),delimiter='\t'):
                if t['level']=='3' and t['model'] in keys:
                    assert abs(r[0,int(t['seed']),keys.index(t['model'])]-float(t['retained']))<.000051
            for t in csv.DictReader((F/'q56_blind/out/published.tsv').open(),delimiter='\t'):
                if t['dataset']=='levir' and t['setting']=='CAD' and t['region']=='valid' and t['model'] in keys:
                    a3=a[1,:3,keys.index(t['model'])].sum(0)
                    c,w=a3[:,0]/a3[:,1]
                    assert abs(w/c-float(t['retained']))<.000051
        print(keys,'r SD',r.std(1))
