import numpy as np, hashlib, hmac, csv, sys
from pathlib import Path
N=500
def select(x,y,key,m):
    data=b'TDP-demo-v1'+np.asarray(x,dtype='<f8').tobytes()+y.astype('u1').tobytes()
    seed=int.from_bytes(hmac.digest(key,data,'sha256'),'big')
    return np.random.default_rng(seed).choice(N,m,replace=False)
def run():
    rows=[]
    for i in range(50):
        rng=np.random.default_rng(i)
        x=rng.normal(size=(1500,40))
        y=(x[:,0]+x[:,1]+rng.normal(size=1500)>0).astype(int)
        key=f'public-demo-{i}'.encode()
        z=y[:N].copy()
        z[0]=1-z[0]
        for m in (5,25):
            a=select(x[:N],y[:N],key,m)
            b=select(x[:N],z,key,m)
            assert np.array_equal(a,select(x[:N],y[:N],key,m))
            t=np.array([rng.choice(N,m,replace=False) for _ in range(999)])
            for w in (1,4,12):
                weights=np.ones(N)
                weights[a]=w
                beta=np.zeros(40)
                for _ in range(100):
                    pred=1/(1+np.exp(-x[:N]@beta))
                    beta-=.2*(x[:N].T@(weights*(pred-y[:N]))/weights.sum()+.01*beta)
                acc=((x[N:]@beta>0)==y[N:]).mean()
                for case,idx,l in [('match',a,y[:N]),('changed',b,z)]:
                    score=-np.logaddexp(0,(1-2*l)*(x[:N]@beta))
                    avg=score[idx].mean()
                    delta=(avg-score.mean())*N/(N-m)
                    p=(1+(score[t].mean(axis=1)>=avg).sum())/1000
                    rows.append([i,m,w,case,delta,p,acc,len(set(a)&set(b))])
    with Path('results.csv').open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow('seed m weight case gap p accuracy overlap'.split())
        out.writerows(rows)
    print('Python',sys.version.split()[0],'NumPy',np.__version__)
    for m in (5,25):
        for w in (1,4,12):
            for c in ('match','changed'):
                r=np.array([u[4:] for u in rows if u[1:4]==[m,w,c]])
                print(m,w,c,*(round(v,5) for v in r.mean(0)),sum(r[:,1]<=.05),sum(r[:,1]<=.01))
    print(rows[:6])
if __name__=='__main__':run()
