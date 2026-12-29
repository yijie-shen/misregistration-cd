"""Q15. Compare majority against one uniformly sampled peer, conditional on answers."""
import argparse,json,csv
from pathlib import Path
from statistics import mean,median
from one import DS,SETS,CONDS,digest,save,files_for,references_for,np
from proxy import summarize

def avg(vals):
    xs=[x for x in vals if x is not None]
    return mean(xs) if xs else None

def diff(a,b):return abs(a-b) if None not in (a,b) else None

ALTS=['family','family_strict','few','few_strict']
def onecase(t,p,ys,*others):
    z=[u for u in ys if u is not None]
    r=dict(truth=t,peers=p,peer_error=diff(t,p),mean_one=avg(diff(v,t) for v in z),
        median_error=diff(median(z),t) if z else None,n=len(ys),answered=len(z),coverage=len(z)/len(ys))
    for k,y in zip(ALTS,others):r[k]=y
    return r

def assess(rows):
    both=[r for r in rows if None not in (r['peer_error'],r['mean_one'])]
    sent=[r for r in rows if r['peers'] is not None]
    target=[r for r in rows if r['truth'] is not None]
    units=sorted(set(r['dataset'] for r in rows))
    def macro(x,k):
        return avg(avg(v[k] for v in x if v['dataset']==d) for d in units)
    q=macro(both,'peer_error');one=macro(both,'mean_one');med=macro(both,'median_error')
    improve=lambda x: bool(x is not None and x>0 and q<=.80*x)
    return dict(points=len(rows),eligible=len(target),sent=len(sent),
                false_accepts=sum(r['truth'] is None for r in sent),
                single_n=sum(r['n'] for r in rows),single_sent=sum(r['answered'] for r in rows),
                single_false=sum(r['answered'] for r in rows if r['truth'] is None),
                single_coverage=macro(target,'coverage'),common=len(both),peers=q,
                single=one,median=med,better_one=improve(one),better_both=improve(one) and improve(med))

def getextra(root,panel,pred,out):
    """Two-model stress cells. Recover pooled IoU counts from saved unperturbed/fixed/following slots."""
    data={}
    for d in ['whu','bandon']:
        meta=json.loads((pred/(d+'.json')).read_text())
        with np.load(pred/(d+'.npz'),allow_pickle=False) as z:
            ids=z['models'].tolist();n=z['count'][0,:,0]
        info={};scores={}
        for model,f in files_for(panel,d).items():
            assert meta['files'][str(f)]==digest(root/f)
            f=root/f.parent/(model+'.npz')
            info[str(f.relative_to(root))]=digest(f)
            with np.load(f,allow_pickle=False) as z:
                assert tuple(z['conditions'])==CONDS
                assert meta['names_sha256']==__import__('hashlib').sha256('\n'.join(z['names'].tolist()).encode()).hexdigest()
                ks=[z['slots'].tolist().index(k) for k in ['clean_V','P1_V','P3_V']]
                c=z['counts'].astype('i8')[:,:,ks,:].sum(0)
                scores[model]={}
                for j,k in enumerate(CONDS):
                    (a,u,f1),(b,v,f2),(e,w,f3)=c[j].tolist()
                    assert a+f1==b+f2 and b+v==e+w
                    scores[model][k]=[int(n[j]),a+u,b+v,a+f1,e+f3,a,b,e]
        assert sorted(scores)==ids
        data[d]=dict(archive=info,truth=scores)
    save(out,data)
def verify(source,seal):
    assert digest(source/'seal.json')==seal
    h=json.loads((source/'seal.json').read_text())
    assert set(h)==set(DS)
    for k in DS:
        p=source/(k+'.json')
        assert digest(p)==h[k] and digest(source/(k+'.npz'))==json.loads(p.read_text())['sha256']

def unpack(pred,d,q10,extra):
    file=pred/(d+'.npz')
    info=json.loads(file.with_suffix('.json').read_text())
    if d in SETS:
        src=json.loads((q10/'sealed'/(d+'.json')).read_text())
        assert info['geometry']==src['geometry'] and info['files']==src['hashes']
        truth=json.loads((q10/'results/truth'/(d+'.json')).read_text())
        true={(r['model'],r['cond']):r['counts'] for r in truth['rows']}
        peers={(r['model'],r['cond']):r['counts'] for r in src['rows'] if r['method']=='peers'}
    else:
        true={(m,k):x for m,table in extra[d]['truth'].items() for k,x in table.items()}
    with np.load(file,allow_pickle=False) as z:
        models=z['models'].tolist();methods=z['method'].tolist();mi=z['mi'].tolist();count=z['count']
        assert tuple(z['conditions'])==CONDS and list(zip(mi,methods))==sorted(references_for(models))
    rows=[];verified=0
    for i,m in enumerate(models):
        for j,k in enumerate(CONDS):
            t=true[m,k]
            a={order:arr[j].tolist() for model,order,arr in zip(mi,methods,count) if model==i}
            for x in a.values():assert x[:3]==t[:3],(d,m,k,x[:3],t[:3])
            if d in SETS:
                assert a['members']==peers[m,k]
                verified+=1
            s={key:summarize(v)['share'] for key,v in a.items()}
            vals=[s[f'one_{u}'] for u in range(len(models)) if u!=i]
            r=onecase(summarize(t)['share'],s['members'],vals,*(s.get(k) for k in ALTS))
            for key in ALTS:r[key+'_possible']=key in s
            rows.append(dict(dataset=d,model=m,cond=k,**r))
    return rows,verified

def summarize_alt(x,key):
    y=[r for r in x if r[key+'_possible']]
    star=[r for r in y if r['truth'] is not None]
    ok=[r for r in star if r[key] is not None]
    sent=[r for r in y if r[key] is not None]
    both=[r for r in ok if r['peers'] is not None]
    return dict(rule=key,possible=len(y),targets=len(star),answered=len(sent),bad=len(sent)-len(ok),
        usable=len(ok),mae=avg(diff(r[key],r['truth']) for r in ok),shared=len(both),
        method_joint=avg(diff(r[key],r['truth']) for r in both),peers_joint=avg(r['peer_error'] for r in both))

def run(pred,extra,seal,q10,out,root=None,panel=None):
    verify(pred,seal)
    if root is not None:getextra(root,panel,pred,extra)
    alt=json.loads(extra.read_text());cases=[];checks=0
    for d in DS:
        rs,n=unpack(pred,d,q10,alt);cases.extend(rs);checks+=n
    summaries=[];rules=[];main=[]
    for name,ks in [('shift',CONDS[3:]),('warp',CONDS[:3])]:
        cells=[r for r in cases if r['cond'] in ks]
        for d in ['primary']+DS:
            yy=[r for r in cells if (r['dataset'] in SETS if d=='primary' else r['dataset']==d)]
            row=dict(group=name,dataset=d,**assess(yy));summaries.append(row)
            if d=='primary':main.append(row)
            else:rules.extend(dict(dataset=d,group=name,**summarize_alt(yy,key)) for key in ALTS)
        for key in ALTS:
            sub=[r for r in rules if r['dataset'] in SETS and r['group']==name and r['rule']==key]
            q=dict(dataset='primary',group=name,rule=key)
            for k in ['possible','targets','answered','bad','usable','shared']:q[k]=sum(r[k] for r in sub)
            for k in ['mae','method_joint','peers_joint']:q[k]=avg(r[k] for r in sub)
            rules.append(q)
    out.mkdir(parents=True)
    for stem,tab in [('scores',cases),('summary',summaries),('families',rules)]:
        with (out/(stem+'.tsv')).open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=tab[0],delimiter='\t',lineterminator='\n')
            w.writeheader();w.writerows(tab)
    assert checks==504
    save(out/'decision.json',dict(count_check=checks,better_one=all(r['better_one'] for r in main),
        better_both=all(r['better_both'] for r in main),seal=seal))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['pred','extra','q10','out','root','panel']:p.add_argument('--'+k,type=Path,required=k not in ['root','panel'])
    p.add_argument('--seal',required=True)
    run(**vars(p.parse_args()))
