"""Q8 part two. Reveal labels only after verifying the frozen proxies."""
import argparse,csv,hashlib,json
from statistics import mean
from pathlib import Path
import numpy as np
from proxy import DOMAINS,load_predictions,statistics,save,summarize,keep

def checksum(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify_seal(folder,expected):
    assert checksum(folder/'seal.json')==expected
    seal=json.loads((folder/'seal.json').read_text())
    assert set(seal)==set(DOMAINS)
    for d,h in seal.items():assert checksum(folder/(d+'.json'))==h

def labels(a,k):
    dx,dy=[(8,0),(-8,0),(0,8),(0,-8)][k]
    return tuple(np.packbits(v,axis=1) for v in (a[24:232,24:232],a[24-dy:232-dy,24-dx:232-dx]))

def reveal(root,panel,d):
    from PIL import Image
    names,dirs,models,pred=load_predictions(root,panel,d)
    y=np.empty((len(names),208,26),'u1');t=np.empty_like(y)
    last=None;dg=hashlib.sha256()
    for i,name in enumerate(names):
        fname,k=name.rsplit('#',1)
        if fname!=last:
            assert Path(fname).name==fname
            path=root/(d+'_test')/'label'/fname
            dg.update(fname.encode()+b'\0'+bytes.fromhex(checksum(path)))
            with Image.open(path) as im:a=np.asarray(im.convert('L'))>127
            last=fname
        r,c=divmod(int(k),a.shape[0]//256)
        y[i],t[i]=labels(a[r*256:r*256+256,c*256:c*256+256],dirs[i])
    data=json.loads((panel/(d+'.json')).read_text())
    assert dg.hexdigest() in data.values(),(d,'source labels changed')
    rows=[]
    for m,q in zip(models,pred):
        for si,side in enumerate(['post','pre']):
            w=statistics(q[0,:,8:-8,1:-1],q[si+1,:,8:-8,1:-1],y,t)
            rows.append(dict(dataset=d,model=m,side=side,method='truth',counts=w.tolist()))
    return rows

def avg(a):
    a=[v for v in a if v is not None]
    return mean(a) if a else None

def quantify(rows,side,method,subset):
    a=[r for r in rows if r['side']==side and r['method']==method and (subset=='all' or r['clean_panel'])]
    out=[]
    for d in sorted(set(r['dataset'] for r in a)):
        pool=[r for r in a if r['dataset']==d]
        true=[r for r in pool if r['target']]
        keepers=[r for r in true if r['eligible']]
        intersection=[r for r in keepers if r['own'] is not None]
        cov=[r for r in keepers if r['cov_truth'] is not None and r['cov_share'] is not None]
        err=lambda k,b:avg(abs(r[k]-r['truth']) for r in b)
        out.append(dict(side=side,method=method,subset=subset,dataset=d,N=len(pool),targets=len(true),answers=len(keepers),
          false_accept=sum(r['eligible'] and not r['target'] for r in pool),refused=sum(not r['eligible'] for r in pool),
          coverage=len(keepers)/len(true) if true else None,mae=err('share',keepers),accuracy=avg((r['share']>=.5)==(r['truth']>=.5) for r in keepers),
          common=len(intersection),joint_mae=err('share',intersection),own_mae=err('own',intersection),
          null_mae=avg(abs(.5-r['truth']) for r in intersection),cov_n=len(cov),
          cov_err=avg(abs(r['cov_share']-r['cov_truth']) for r in cov),cov_vs_iou=err('cov_share',cov)))
    macro={k:avg(r[k] for r in out) for k in ('coverage','mae','accuracy','joint_mae','own_mae','null_mae','cov_err','cov_vs_iou')}
    macro.update({k:sum(r[k] for r in out) for k in ('N','targets','answers','false_accept','refused','common','cov_n')})
    eligible=[r for r in out if r['targets']]
    macro['eligible_datasets']=len(eligible)
    macro['three_plus']=sum(r['targets']>=3 for r in eligible)
    macro['all_covered']=all(r['answers']>0 for r in eligible)
    m=macro
    m['passed']=bool(m['three_plus']>=3 and m['all_covered'] and m['coverage']>=.8 and m['mae']<=.10
        and m['common']>0 and m['joint_mae']<=.8*m['own_mae'] and m['joint_mae']<=.8*m['null_mae'])
    return out,dict(side=side,method=method,subset=subset,**macro)

def writer(path,a):
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=a[0].keys(),delimiter='\t',lineterminator='\n')
        w.writeheader();w.writerows(a)
def score(sealed,truth,out,expected):
    verify_seal(sealed,expected)
    rows=[]
    for d in DOMAINS:
        masks=json.loads((truth/(d+'.json')).read_text())
        src=json.loads((sealed/(d+'.json')).read_text())
        index=lambda r:(r['model'],r['side'])
        target={index(r):summarize(r['counts']) for r in masks}
        own={index(r):summarize(r['counts'])['share'] for r in src if r['method']=='self'}
        assert set(target)==set(own) and len(target)==len(masks)
        for r in src:
            m=r['model'];q=index(r);b=target[q];z=summarize(r['counts'])
            assert all(z[k]==r[k] for k in z)
            rows.append(dict(dataset=d,model=m,side=r['side'],method=r['method'],clean_panel=int(keep(d,m)),
                **z,truth=b['share'],cov_truth=b['cov_share'],target=b['eligible'],truth_loss=b['loss'],own=own[q]))
    out.mkdir(parents=True)
    writer(out/'models.tsv',rows)
    tables=[];metrics=[]
    for side in ('post','pre'):
        for meth in ('peers','self','soft','family','clean_panel'):
            for label in (['clean'] if meth=='clean_panel' else ['all','clean']):
                tbl,o=quantify(rows,side,meth,label)
                tables.extend(tbl);metrics.append(o)
    writer(out/'per_dataset.tsv',tables)
    writer(out/'macro.tsv',metrics)
    save(out/'decision.json',dict(primary=metrics[0],seal=expected,
        note='Exploratory gate only for peers post all. Other summaries are descriptive.'))

def main():
    p=argparse.ArgumentParser()
    for s in ('sealed','truth','out'):p.add_argument('--'+s,required=True,type=Path)
    for s in ('root','panel'):p.add_argument('--'+s,type=Path)
    p.add_argument('--seal',required=True)
    a=p.parse_args()
    verify_seal(a.sealed,a.seal)
    if a.root:
        a.truth.mkdir(parents=True)
        for d in DOMAINS:
            h=save(a.truth/(d+'.json'),reveal(a.root,a.panel,d))
            print('verified',d,h,flush=True)
    score(a.sealed,a.truth,a.out,a.seal)
if __name__=='__main__':main()
