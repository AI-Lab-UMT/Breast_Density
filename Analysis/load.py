import numpy as np, pandas as pd
import os
HERE=os.path.dirname(os.path.abspath(__file__))
# marker files A_2.csv ... D_2.csv are in the repository root (unchanged image-level files)
REPO=os.environ.get('BD_REPO', os.path.dirname(HERE))
ZIPX=os.path.join(HERE, 'data')   # bimodality_in_polygon_metrics.csv
def load_markers():
    parts=[]
    for k,c in enumerate('ABCD'):
        a=pd.read_csv(f'{REPO}/{c}_2.csv').to_numpy()
        df=pd.DataFrame({'M1':a[:,0],'M2':a[:,4],'M3':a[:,19],'M4':a[:,20],'SD':a[:,3],'SVB':a[:,6],'age':a[:,22],
                         'cls':k,'row':np.arange(len(a))})
        parts.append(df)
    return pd.concat(parts,ignore_index=True)
def load_poly():
    return pd.read_csv(f'{ZIPX}/bimodality_in_polygon_metrics.csv')

def pseudo_groups(d):
    """Reconstruct bilateral pairs: adjacent rows (same density file) with equal age and similar markers.
    Returns array of group ids (pairs share an id) and a boolean 'paired' flag."""
    Z=d[['M1','M2','M3','M4']].values; Z=(Z-Z.mean(0))/Z.std(0)
    gid=np.full(len(d),-1); paired=np.zeros(len(d),bool); nxt=0
    for k in sorted(d.cls.unique()):
        idx=np.where(d.cls.values==k)[0]; n=len(idx)
        age=d.age.values[idx]; z=Z[idx]
        # weight for pairing (i,i+1): only if equal age; bonus for similarity
        w=np.full(n-1,-np.inf)
        dist=np.linalg.norm(z[1:]-z[:-1],axis=1)
        ok=(age[1:]==age[:-1])
        w[ok]=1.0+0.05*np.clip(3.0-dist[ok],-3,3)
        f=np.zeros(n+1); choice=np.zeros(n+1,int)
        for i in range(1,n+1):
            f[i]=f[i-1]; choice[i]=0
            if i>=2 and np.isfinite(w[i-2]) and f[i-2]+w[i-2]>f[i]:
                f[i]=f[i-2]+w[i-2]; choice[i]=1
        i=n; pairs=[]
        while i>0:
            if choice[i]==1: pairs.append((i-2,i-1)); i-=2
            else: i-=1
        for a,b in pairs:
            gid[idx[a]]=gid[idx[b]]=nxt; paired[idx[a]]=paired[idx[b]]=True; nxt+=1
        for j in idx:
            if gid[j]<0: gid[j]=nxt; nxt+=1
    return gid, paired

def make_groups(d):
    """Pseudo patient ids. Attaches the third CC image (one woman had three) to its pair;
    returns gid and 'discordant' = images of women whose two breasts had different density (excluded at patient level)."""
    gid,paired=pseudo_groups(d)
    Z=d[['M1','M2','M3','M4']].values; Z=(Z-Z.mean(0))/Z.std(0)
    C=np.where(d.cls.values==2)[0]; best=None
    for j in C[~paired[C]]:
        r=d.row.values[j]
        for i in C:
            if abs(d.row.values[i]-r)==1 and d.age.values[i]==d.age.values[j] and paired[i]:
                dist=np.linalg.norm(Z[i]-Z[j])
                if best is None or dist<best[0]: best=(dist,j,i)
    disc=~paired.copy()
    if best is not None:
        _,j,i=best; gid[j]=gid[i]; disc[j]=False
    return gid, disc
