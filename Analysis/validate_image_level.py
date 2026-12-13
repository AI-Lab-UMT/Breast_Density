import os
# Reproduce the notebook's image-level protocol (global StandardScaler, StratifiedKFold seed 42, 100 inits per fold)
import sys, time, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load import *; from mlp import train_many, predict
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, recall_score
d=load_markers(); X=d[['M1','M2','M3','M4']].values; y4=d.cls.values
out={}
for task in ['ABCD','AB_CD']:
    y = y4 if task=='ABCD' else (y4>=2).astype(int); K=4 if task=='ABCD' else 2
    Xs=StandardScaler().fit_transform(X)
    folds=list(StratifiedKFold(5,shuffle=True,random_state=42).split(Xs,y))
    tr=[f[0] for f in folds for r in range(100)]; te=[f[1] for f in folds for r in range(100)]
    seeds=[1000*fi+r for fi in range(5) for r in range(100)]
    t0=time.time(); P=train_many(Xs,y,tr,K,seeds); dt=time.time()-t0
    acc=[];auc=[];f1=[];se=[]
    for m in range(len(tr)):
        p=predict(P,Xs[te[m]],m); yt=y[te[m]]; yp=p.argmax(1)
        acc.append(accuracy_score(yt,yp)); f1.append(f1_score(yt,yp,average='weighted'))
        if K==2: auc.append(roc_auc_score(yt,p[:,1])); se.append(recall_score(yt,yp))
        else: auc.append(roc_auc_score(yt,p,multi_class='ovr')); se.append(recall_score(yt,yp,average='weighted'))
    r={k:(100*np.mean(v),100*np.std(v)) for k,v in zip(['acc','auc','f1','se'],[acc,auc,f1,se])}
    out[task]=r; print(task,'train time %.1fs for %d models'%(dt,len(tr)), {k:'%.2f ± %.2f'%v for k,v in r.items()}, flush=True)
json.dump(out,open('results/res_validate_image_level.json','w'),indent=1)
