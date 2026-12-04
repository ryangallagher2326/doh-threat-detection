"""Compare metadata-only DoH flow classifiers; no payloads or network access."""
import argparse, json, time, hashlib, platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_score, recall_score, accuracy_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FEATURES = ['Duration','FlowBytesSent','FlowBytesReceived','FlowSentRate','FlowReceivedRate','PacketLengthMean','PacketLengthStandardDeviation','PacketTimeMean','PacketTimeStandardDeviation','ResponseTimeTimeMean']
RULES = ['FlowBytesSent','FlowBytesReceived','FlowSentRate','FlowReceivedRate']
SEED = 42

def load(paths):
    frames=[]
    for path in paths:
        df=pd.read_csv(path, low_memory=False)
        df.columns=df.columns.str.strip()
        if 'Label' not in df: raise ValueError(f'{path}: missing Label column')
        labels=df.Label.astype(str).str.strip().str.lower()
        if not labels.isin(['benign','malicious']).all(): raise ValueError(f'{path}: expected Layer 2 Benign/Malicious labels, got {labels.unique()}')
        cols=[c for c in FEATURES if c in df]
        if not set(RULES).issubset(cols): raise ValueError(f'{path}: missing required byte/rate columns')
        f=df[cols].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
        f['label']=labels.map({'benign':0,'malicious':1})
        frames.append(f)
    d=pd.concat(frames,ignore_index=True,join='inner')
    cols=[c for c in FEATURES if c in d]
    # Remove exact duplicate feature vectors, including conflicting labels.
    before=len(d)
    conflicts=d.groupby(cols,dropna=False)['label'].transform('nunique')>1
    d=d.loc[~conflicts].drop_duplicates(subset=cols).reset_index(drop=True)
    if d.label.nunique()!=2: raise ValueError('Both classes required after cleaning')
    return d,cols,{'raw_rows':before,'removed_conflicting_rows':int(conflicts.sum()),'removed_duplicate_rows':before-int(conflicts.sum())-len(d)}

def demo(path):
    rng=np.random.default_rng(SEED); n=6000; y=np.repeat([0,1],n//2)
    duration=rng.lognormal(1+y*.35,1,n)
    sent=rng.lognormal(7+y*.7,1.1,n); received=rng.lognormal(7.6+y*.2,1.2,n)
    d=pd.DataFrame(dict(Duration=duration,FlowBytesSent=sent,FlowBytesReceived=received,FlowSentRate=sent/duration,FlowReceivedRate=received/duration,PacketLengthMean=rng.normal(500+y*100,100,n),PacketLengthStandardDeviation=rng.uniform(30,200,n),PacketTimeMean=rng.lognormal(-2-y*.5,.7,n),PacketTimeStandardDeviation=rng.lognormal(-2,.8,n),Label=np.where(y,'Malicious','Benign')))
    d.to_csv(path,index=False)

def run(paths,out,synthetic=False):
    out.mkdir(parents=True,exist_ok=True)
    d,cols,clean=load(paths)
    train,test=train_test_split(d,test_size=.25,random_state=SEED,stratify=d.label)
    cols=[c for c in cols if train[c].notna().any()]
    if not set(RULES).issubset(cols): raise ValueError('Missing usable training rule features')
    imp=SimpleImputer(strategy='median'); a=imp.fit_transform(train[cols]); b=imp.transform(test[cols]); yt=test.label.to_numpy(); ya=train.label.to_numpy()
    idx=[cols.index(c) for c in RULES]; thresholds=np.quantile(a[ya==0][:,idx],.99,axis=0)
    results=[]; predictions={}; importance={}
    def evaluate(name,fn,fit_seconds):
        timings=[]
        for _ in range(5):
            t=time.perf_counter(); pred=fn(b); timings.append(time.perf_counter()-t)
        tn,fp,fn_,tp=confusion_matrix(yt,pred,labels=[0,1]).ravel()
        results.append(dict(method=name,accuracy=accuracy_score(yt,pred),precision=precision_score(yt,pred,zero_division=0),recall=recall_score(yt,pred,zero_division=0),false_positive_rate=fp/(fp+tn),fit_seconds=fit_seconds,predict_us_per_flow=np.median(timings)*1e6/len(b),tn=int(tn),fp=int(fp),fn=int(fn_),tp=int(tp)))
        predictions[name]=pred
    evaluate('Threshold rules',lambda x:(x[:,idx]>thresholds).any(axis=1).astype(int),0.)
    for name,model in [('Decision tree',DecisionTreeClassifier(max_depth=6,min_samples_leaf=20,class_weight='balanced',random_state=SEED)),('Random forest',RandomForestClassifier(n_estimators=50,max_depth=10,min_samples_leaf=10,class_weight='balanced',random_state=SEED,n_jobs=1))]:
        t=time.perf_counter(); model.fit(a,ya); elapsed=time.perf_counter()-t
        evaluate(name,model.predict,elapsed); importance[name]=dict(zip(cols,model.feature_importances_.tolist()))
    metrics=pd.DataFrame(results); metrics.to_csv(out/'metrics.csv',index=False)
    pd.DataFrame({'actual':yt,**predictions}).to_csv(out/'predictions.csv',index=False)
    d.groupby('label')[cols].median().T.to_csv(out/'feature_medians.csv')
    meta={'synthetic':synthetic,'inputs':[{'file':p.name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths],**clean,'train_counts':train.label.value_counts().sort_index().to_dict(),'test_counts':test.label.value_counts().sort_index().to_dict(),'features':cols,'thresholds':dict(zip(RULES,thresholds.tolist())),'importance':importance,'python':platform.python_version(),'sklearn':sklearn.__version__,'seed':SEED}
    (out/'run.json').write_text(json.dumps(meta,indent=2))
    ax=metrics.set_index('method')[['accuracy','precision','recall','false_positive_rate']].plot.bar(figsize=(8,4),rot=0); ax.set_ylim(0,1.05); ax.set_ylabel('Fraction'); ax.set_title('Synthetic demonstration' if synthetic else 'Held-out DoH flows'); ax.legend(loc='upper center',fontsize=8); plt.tight_layout(); plt.savefig(out/'comparison.png',dpi=160); plt.close()
    ax=pd.Series(importance['Random forest']).sort_values().plot.barh(figsize=(8,4)); ax.set_xlabel('Impurity-based importance'); ax.set_title('Synthetic feature importance' if synthetic else 'Random forest feature importance'); plt.tight_layout(); plt.savefig(out/'importance.png',dpi=160); plt.close()
    print(metrics.to_string(index=False)); return meta,metrics

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--data',nargs='+',type=Path); p.add_argument('--demo',action='store_true'); p.add_argument('--out',type=Path,default=Path('results')); args=p.parse_args()
    if bool(args.data)==args.demo: p.error('Choose exactly one of --data or --demo')
    args.out.mkdir(parents=True,exist_ok=True)
    if args.demo:
        path=args.out/'synthetic.csv'; demo(path); paths=[path]
    else: paths=args.data
    run(paths,args.out,args.demo)
