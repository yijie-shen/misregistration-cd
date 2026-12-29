"""Use the actual Q56 draw code. Expose the crop loop without editing the archived script."""
import inspect, sys, textwrap
from pathlib import Path
import cv2
import numpy as np
F=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(F/'q56_blind'),str(F.parent/'scripts')]
import published as pub, cargo_region as cr

def extract(source,begin,end,header,tail,env):
    text=inspect.getsource(source)
    block=textwrap.dedent(text[text.index(begin):text.index(end)])
    code=header+'\n'+textwrap.indent(block,'    ')+'\n'+tail
    env=vars(env).copy()
    exec(compile(code,inspect.getfile(source),'exec'),env)
    return env['draw_one']

cargo=extract(cr.job,'            rng = np.random.default_rng([2026, 63, seed, i])',
              '                    for j, a in enumerate(A):','def draw_one(i,seed):',
              '            yield r,c,ok,M[-1],sx+c,sy+r',cr)
draw=extract(pub.job,'                t = old.get(c) or draw(c,','; box = t.get',
             'def draw_one(c,i,s,rep):\n    old={}; q=SET.index(c)',
             "    t['interp']=cv2.INTER_LINEAR\n    return t,inside",pub)

def crops(x):
    return np.stack([x[r:r+256,c:c+256] for r in cr.N0 for c in cr.N0])

def transform(name,i,x,rep=0,mask=False):
    if name=='CARGO_3':
        out=[]; valid=[]
        for r,c,ok,(my,mx),sx,sy in cargo(i,rep):
            if mask:out.append(x[my,mx])
            else:
                assert min(sx.min(),sy.min())>=0 and max(sx.max(),sy.max())<=1023
                out.append(cv2.remap(x,sx.astype('f'),sy.astype('f'),cv2.INTER_LINEAR))
            valid.append(ok)
        return np.stack(out),np.stack(valid)
    t,v=draw(name,i,len(x),rep)
    return pub.base.warp(x,t,nearest=mask),v

def stack(x):
    return np.stack(pub.rc.tiles(x))
def whole(x):
    n=round(len(x)**.5)
    return x.reshape(n,n,256,256).transpose(0,2,1,3).reshape(n*256,n*256)
