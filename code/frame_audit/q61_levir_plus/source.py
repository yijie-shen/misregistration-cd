"""Run only on the rented node. TorchGeo revisions. LEVIR-CD+ uses the repository LFS SHA-256."""
from pathlib import Path
from zipfile import ZipFile
import csv, hashlib, io, os, subprocess, sys
import numpy as np
from PIL import Image
W=Path(os.environ.get('WORK','.'))
O=Path(os.environ.get('OUT','.'))
repo='satellite-image-deep-learning/LEVIR-CD'
rev='6a6bb0a5b389403d81c05e33bf08bc0b9e5f13a6'
pins={'test':('07d5dd89e46f5c1359e2eca746989ed9',128),
      'val':('f7b857978524f9aa8c3bf7f94e3047a4',64),
      'train':('a638e71f480628652dea78d8544307e4',445),
      'LEVIR-CD+':('11c81c57f19882b0b387869ccb26ae35a624c6b713e17276a5b74f52adcc6344',348)}
def fetch(url,path,h,alg='md5'):
    check=lambda p:hashlib.file_digest(p.open('rb'),alg).hexdigest()==h
    if path.exists() and check(path):return path
    for host in ['hf-mirror.com','huggingface.co']:
        tmp=path.with_suffix('.part')
        r=subprocess.run(['curl','-q','--proto','=https','--proto-redir','=https','-fsSL','--connect-timeout','18','--max-time','750','--speed-limit','4096','--speed-time','60','--retry','1','-o',str(tmp),'https://'+host+'/datasets/'+url])
        if r.returncode==0 and check(tmp):
            tmp.replace(path)
            return path
    raise RuntimeError('download or hash: '+path.name)
def get(k):
    sha,n=pins[k]
    revision=rev if k!='LEVIR-CD+' else 'd4f83dcbb571ee7573079129a5c327d18592a849'
    alg='sha256' if k=='LEVIR-CD+' else 'md5'
    path=W/(k+'.zip')
    tmp=path.with_suffix('.part')
    if alg=='sha256' and not path.exists() and tmp.exists():
        with tmp.open('rb') as f:
            if hashlib.file_digest(f,alg).hexdigest()==sha:tmp.replace(path)
    print('VERIFY',k,alg,sha)
    return fetch(f'{repo}/resolve/{revision}/{k}.zip',path,sha,alg)
def index(z,k):
    by={}
    for p in z.namelist():
        a=Path(p)
        if a.suffix.lower()!='.png' or a.name.startswith('._'):continue
        if k=='LEVIR-CD+' and 'test' not in a.parts:continue
        col=a.parent.name
        if col in ['A','B','label']:
            assert col not in by.setdefault(a.name,{})
            by[a.name][col]=p
    assert len(by)==pins[k][1] and all(len(x)==3 for x in by.values()),(k,len(by))
    return dict(sorted(by.items()))
def restore(k,keep,target):
    with ZipFile(get(k)) as z:
        idx=index(z,k)
        for name in keep or idx:
            for c,p in idx[name].items():
                x=target/c/name
                x.parent.mkdir(parents=True,exist_ok=True)
                x.write_bytes(z.read(p))
def compare():
    old=set()
    rows=[]
    keep=[]
    for key in pins:
        with ZipFile(get(key)) as z:
            for n,r in index(z,key).items():
                dig=[hashlib.sha256(z.read(r[c])).hexdigest() for c in 'AB']
                plus=key=='LEVIR-CD+'
                dup=plus and bool(old.intersection(dig))
                rows.append([key,n,*dig,int(dup)])
                if not plus:old.update(dig)
                elif not dup:keep.append(n)
    with (O/'overlap.tsv').open('w') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n')
        w.writerow(['split','file','A_sha256','B_sha256','excluded'])
        w.writerows(rows)
    print('Q61 compared 637 vs 348; excluded pairs',348-len(keep))
    if 348-len(keep)>20:
        (O/'STOP').write_text('Q61 overlap > 20: '+str(348-len(keep)))
        sys.exit(42)
    restore('LEVIR-CD+',keep,W/'levirplus_test')
    (W/'verified').write_text('\n'.join(keep))
def sysu():
    import pyarrow.parquet as pq,json
    spec=json.loads(Path(__file__).with_name('sysu.json').read_text())
    i=0
    for s in spec['shards']:
        p=fetch(spec['base']+s['path'],W/Path(s['path']).name,s['sha256'],'sha256')
        for b in pq.ParquetFile(p).iter_batches(32,columns=['imageA','imageB','label']):
            for row in b.to_pylist():
                for c in ['A','B','label']:
                    path=W/'sysu_test'/c/f'sysu_{i:04d}.png'
                    path.parent.mkdir(parents=True,exist_ok=True)
                    data=row[c if c=='label' else 'image'+c]['bytes']
                    with Image.open(io.BytesIO(data)) as im:im.convert('L' if c=='label' else 'RGB').save(path,compress_level=1)
                i+=1
    assert i==4000
if __name__=='__main__':
    {'levir':lambda:restore('test',None,W/'levir_test'),'sysu':sysu,'levirplus':compare}[sys.argv[1]]()
