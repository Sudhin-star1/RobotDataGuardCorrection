"""RobotDataGuard: real demonstrations, controlled action shifts, offline neural regression."""
import argparse, csv, hashlib, json, platform, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow
import sklearn
from sklearn.neural_network import MLPRegressor
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
from sklearn.metrics import precision_recall_fscore_support
from fetch_data import ROOT, REPO, REVISION, FILES

# Fixed protocol. Pilot is only a software check.
SEEDS = [202601, 202602, 202603, 202604, 202605]
SHIFTS = [4, 8, 12]  # frames; signs randomized per corrupted episode
MARGIN = 12
LAG_MAX = 20
HISTORY = 4
EPOCHS = 80
CONDITIONS = ["persistence", "clean", "corrupted", "filtered", "random_matched"]
EXPECTED = {
    "meta/info.json": "254909942a6cbfb4692a239e4d0aa5c68ec8eb16f81b6593985ea7f2bb2823e3",
    "data/chunk-000/file-000.parquet": "579ad57e2454359fa9f2c0e83525991bd2e0305b7b2914d0b1181da3c6ad9949",
}

def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def load_episodes(root=ROOT):
    for name,h in EXPECTED.items():
        if digest(root/name)!=h: raise ValueError(f"Dataset hash differs: {name}; remove damaged file and refetch")
    info=json.loads((root/FILES[0]).read_text())
    assert info["fps"]==30 and info["total_episodes"]==50 and info["total_frames"]==11939
    names=info["features"]["action"]["names"]
    assert names==info["features"]["observation.state"]["names"] and len(names)==6
    cols=["episode_index","frame_index","timestamp","observation.state","action"]
    df=pd.read_parquet(root/FILES[1],columns=cols)
    assert len(df)==11939
    episodes={}
    for eid,g in df.groupby("episode_index"):
        g=g.sort_values("frame_index")
        ix=g["frame_index"].to_numpy()
        t=g["timestamp"].to_numpy()
        s=np.stack(g["observation.state"]).astype(np.float64)
        a=np.stack(g["action"]).astype(np.float64)
        assert np.array_equal(ix,np.arange(len(g))), f"Frame index issue {eid}"
        assert np.allclose(np.diff(t),1/30,atol=.002), f"Timestamp issue {eid}"
        assert a.shape==s.shape==(len(g),6) and np.isfinite(s).all() and np.isfinite(a).all()
        assert len(g)>2*(MARGIN+LAG_MAX)+HISTORY+10
        episodes[int(eid)]=(s,a)
    assert sorted(episodes)==list(range(50))
    return episodes,names

def split(ids,seed):
    p=np.random.default_rng(seed).permutation(sorted(ids))
    return [int(x) for x in p[:8]], [int(x) for x in p[8:40]], [int(x) for x in p[40:]]

def shifted(ep,delta=0):
    """Same central support even when clean; no wraparound, padding or cross-episode leakage."""
    s,a=ep
    assert abs(delta)<=MARGIN
    i=np.arange(MARGIN,len(s)-MARGIN)
    return s[i].copy(), a[i+delta].copy()

def alignment_lag(ep):
    """Estimate offset using correlation of joint-position increments, equal overlap at every lag."""
    s,a=ep
    ds=np.diff(s,axis=0); da=np.diff(a,axis=0)
    i=np.arange(LAG_MAX,len(ds)-LAG_MAX)
    x=ds[i]-ds[i].mean(axis=0)
    scores=[]
    for k in range(-LAG_MAX,LAG_MAX+1):
        y=da[i+k]-da[i+k].mean(axis=0)
        norm=np.sqrt((x*x).sum(axis=0)*(y*y).sum(axis=0))
        valid=norm>1e-8
        score=float(np.mean((x*y).sum(axis=0)[valid]/norm[valid])) if valid.any() else -1.
        scores.append((score,k))
    return max(scores,key=lambda item:(item[0],-abs(item[1]),-item[1]))[1]

def calibrate(episodes,cal):
    lags=np.array([alignment_lag(shifted(episodes[i])) for i in cal])
    center=float(np.median(lags))
    tolerance=max(3.,float(np.ceil(np.quantile(np.abs(lags-center),.9)))+1.)
    # Same calibration scale is used for all conditions; no test labels enter normalization.
    actions=np.concatenate([shifted(episodes[i])[1] for i in cal])
    scale=np.maximum(actions.std(axis=0),1e-3)
    return center,tolerance,scale,lags.tolist()

def examples(ep):
    s,a=ep
    t=np.arange(HISTORY,len(s))
    x=np.concatenate([s[t],s[t-2],s[t-4]],axis=1)
    return x,a[t],s[t]

def concat_examples(episodes,ids):
    if not ids: raise ValueError("Filter retained zero episodes; report failure, do not silently change threshold")
    xs,ys,ss=zip(*(examples(episodes[i]) for i in ids))
    return np.concatenate(xs),np.concatenate(ys),np.concatenate(ss)

def fit_predict(train,test,scale,seed):
    x,y,s=train; xt,_,st=test
    mu=x.mean(axis=0); sd=np.maximum(x.std(axis=0),1e-3)
    # Residual network predicts action minus current state. Persistence is explicit baseline.
    model=MLPRegressor(hidden_layer_sizes=(64,64),activation="relu",solver="adam",
                       batch_size=128,learning_rate_init=.001,max_iter=EPOCHS,
                       random_state=seed,shuffle=True,tol=0,n_iter_no_change=EPOCHS+1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",ConvergenceWarning)
        with threadpool_limits(limits=1):
            model.fit((x-mu)/sd,(y-s)/scale)
            pred=model.predict((xt-mu)/sd)*scale+st
    return pred,int(model.n_iter_)

def choose_rows(group,n,rng):
    ix=rng.choice(len(group[0]),n,replace=False)
    return tuple(a[ix] for a in group)

def write_csv(path,rows):
    if not rows: raise ValueError(f"No rows for {path}")
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def evaluate(pred,testparts,scale,seed,shift,condition):
    rows=[]; start=0
    for eid,(x,y,s) in testparts:
        p=pred[start:start+len(y)];start+=len(y)
        assert p.shape==y.shape and np.isfinite(p).all()
        per_joint=np.abs(p-y).mean(axis=0)
        rows.append({"seed":seed,"shift_frames":shift,"condition":condition,"test_episode":eid,
                     "frames":len(y),"normalized_mae":float(np.mean(per_joint/scale)),
                     **{f"mae_joint_{j}":float(v) for j,v in enumerate(per_joint)}})
    assert start==len(pred)
    return rows

def run(episodes,names,out,pilot):
    seeds=[999] if pilot else SEEDS
    severities=[8] if pilot else SHIFTS
    metrics=[]; audits=[]; training=[]; splits=[]
    for seed in seeds:
        cal,train,test=split(episodes,seed)
        assert not(set(cal)&set(train) or set(train)&set(test) or set(cal)&set(test))
        rng=np.random.default_rng(seed+100)
        corrupt_ids=set(int(i) for i in rng.choice(train,len(train)//2,replace=False))
        signs={i:(-1 if j%2==0 else 1) for j,i in enumerate(sorted(corrupt_ids))}
        center,tol,scale,lags=calibrate(episodes,cal)
        splits.append({"seed":seed,"calibration":cal,"training":train,"test":test,
                       "calibration_lags":lags,"lag_center":center,"lag_tolerance":tol,
                       "action_scale":scale.tolist(),"injected_ids":sorted(corrupt_ids)})
        clean={i:shifted(episodes[i]) for i in train}
        testclean={i:shifted(episodes[i]) for i in test}
        testparts=[(i,examples(testclean[i])) for i in test]
        testarray=concat_examples(testclean,test)
        clean_train=concat_examples(clean,train)
        clean_pred,clean_epochs=fit_predict(clean_train,testarray,scale,seed)
        for severity in severities:
            delta={i:signs[i]*severity if i in corrupt_ids else 0 for i in train}
            dirty={i:shifted(episodes[i],delta[i]) for i in train}
            # Detector receives only the recorded arrays and calibration constants.
            est={i:alignment_lag(dirty[i]) for i in train}
            flag={i:abs(est[i]-center)>tol for i in train}
            keep=[i for i in train if not flag[i]]
            for i in train:
                audits.append({"seed":seed,"shift_frames":severity,"episode":i,
                               "estimated_lag":est[i],"calibration_center":center,"tolerance":tol,
                               "flagged":int(flag[i]),"injected_shift":delta[i],"injected":int(i in corrupt_ids)})
            dirty_train=concat_examples(dirty,train)
            # Random episode control retains the same number of episodes; then match exact row budget.
            match_rng=np.random.default_rng(seed*37+severity)
            random_ids=[int(i) for i in match_rng.choice(train,len(keep),replace=False)]
            if not keep:
                raise RuntimeError(f"Filter removed all episodes: seed={seed}, severity={severity}")
            fg=concat_examples(dirty,keep); rg=concat_examples(dirty,random_ids)
            n=min(len(fg[0]),len(rg[0]))
            fg=choose_rows(fg,n,match_rng); rg=choose_rows(rg,n,match_rng)
            models={"persistence":(testarray[2],0,[],0),
                    "clean":(clean_pred,clean_epochs,train,len(clean_train[0]))}
            for name,ids,group in [("corrupted",train,dirty_train),("filtered",keep,fg),("random_matched",random_ids,rg)]:
                pred,epochs=fit_predict(group,testarray,scale,seed)
                models[name]=(pred,epochs,ids,len(group[0]))
            for name,(pred,epochs,ids,count) in models.items():
                metrics.extend(evaluate(pred,testparts,scale,seed,severity,name))
                training.append({"seed":seed,"shift_frames":severity,"condition":name,
                                 "episodes":len(ids),"frames":count,"epochs":epochs,
                                 "selected_episode_ids":" ".join(map(str,ids))})
            print(f"seed={seed} shift={severity}: flagged={sum(flag.values())}/32, matched frames={n}",flush=True)
    write_csv(out/"audit.csv",audits)
    write_csv(out/"test_metrics.csv",metrics)
    write_csv(out/"training.csv",training)
    (out/"splits.json").write_text(json.dumps(splits,indent=2)+"\n")
    manifest={"pilot":pilot,"repo":REPO,"revision":REVISION,"dataset_sha256":EXPECTED,"joint_names":names,
              "seeds":seeds,"shift_frames":severities,"fps":30,"episodes":50,"raw_frames":11939,
              "calibration_episodes":8,"training_episodes":32,"test_episodes":10,
              "corrupt_fraction":.5,"margin_frames":MARGIN,"lag_max":LAG_MAX,"epochs":EPOCHS,
              "python":sys.version,"numpy":np.__version__,"pandas":pd.__version__,"pyarrow":pyarrow.__version__,
              "sklearn":sklearn.__version__,"platform":platform.platform(),
              "source_sha256":{f:digest(Path(__file__).resolve().parent/f) for f in ["fetch_data.py","experiment.py","analyze.py"]}}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--pilot",action="store_true");p.add_argument("--inspect",action="store_true")
    a=p.parse_args()
    episodes,names=load_episodes()
    if a.inspect:
        print("Real dataset:",REPO,REVISION,"episodes:",len(episodes),"frames:",sum(len(s) for s,_ in episodes.values()))
        print("Joint names:",names,"episode lengths:",min(len(s) for s,_ in episodes.values()),max(len(s) for s,_ in episodes.values()))
        return
    a.out.mkdir(parents=True,exist_ok=False)
    run(episodes,names,a.out,a.pilot)
if __name__=="__main__": main()
