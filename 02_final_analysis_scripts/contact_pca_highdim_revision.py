#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PCB revision: high-dimensional contact PCA and reproducible cluster coverage.

Run in WSL with the original non-gating contact feature directory:
  python contact_pca_highdim_revision.py --input /mnt/d/cypx/contact_pca_nongating --threads 6

Dependencies: numpy, pandas, scipy, scikit-learn, matplotlib, threadpoolctl.
Input mmap is opened READ-ONLY. No coordinates/trajectories are needed.
New results are written to a separate folder (or --output).
PCA: exact pooled centered covariance, unscaled contact features, no whitening.
Cluster analysis: 200 clusters and PC90 as primary; other dimensions and K
are sensitivity checks. Clusters describe observed conformations, not true
metastable states or equilibrium ensembles.
"""
from __future__ import annotations
import argparse
import itertools
import json
import platform
import sys
import time
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.linalg import eigh
from scipy.linalg.blas import dsyrk
from scipy.stats import rankdata
import sklearn
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = {
    "Random": ["random", "random1", "random2"],
    "MSM-RMSD": ["test1", "test1_1", "test1_2"],
    "AL+RL": ["test2_AL_RL", "test2_AL_RL_rep2", "test2_AL_RL_rep3"],
    "Deep Adaptive": ["test3_Deep_Adaptive", "test3_Deep_Adaptive_1", "test3_Deep_Adaptive_2"],
}
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
THRESHOLD = 3
SEED = 20260727

def log(s):
    print(time.strftime("[%H:%M:%S]"), s, flush=True)

def args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True,
                   help="Directory with mmap + frame_metadata.csv + selected_contact_features.csv")
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--batch", type=int, default=1000)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--dpi", type=int, default=1000)
    return p.parse_args()

def open_input(folder):
    meta = pd.read_csv(folder/"frame_metadata.csv")
    features = pd.read_csv(folder/"selected_contact_features.csv")
    required = ["row_index","strategy","run","replicate","cycle","trajectory_frame","time_ps"]
    if not set(required).issubset(meta) or not {"feature_index"}.issubset(features):
        raise ValueError("Metadata schema differs from the original PCA extraction.")
    if not np.array_equal(meta.row_index, np.arange(len(meta))):
        raise ValueError("Metadata row_index must be contiguous, in original mmap order.")
    if not np.array_equal(features.feature_index, np.arange(len(features))):
        raise ValueError("Feature indices must be contiguous, in original mmap order.")
    if meta[required].isna().any().any():
        raise ValueError("Missing metadata values.")
    expected = {(s,r,i) for s, rs in RUNS.items() for i,r in enumerate(rs,1)}
    actual = set(meta[["strategy","run","replicate"]].itertuples(index=False,name=None))
    if actual != expected:
        raise ValueError(f"Unexpected runs: {actual ^ expected}")
    counts = meta.groupby(["strategy","run","cycle"]).size()
    if len(counts) != 240 or counts.nunique() != 1:
        raise ValueError("Expected 240 segments of equal frame count.")
    for run, group in meta.groupby("run"):
        if set(group.cycle) != set(range(1,21)):
            raise ValueError(f"{run}: missing or unexpected cycles")
    for (_, _), group in meta.groupby(["run","cycle"]):
        if not np.all(np.diff(group.trajectory_frame.to_numpy()) > 0):
            raise ValueError("Non-increasing trajectory frame index.")
    shape = (len(meta),len(features))
    path = folder/"contact_features.float32.mmap"
    expected_bytes = int(np.prod(shape))*4
    if path.stat().st_size != expected_bytes:
        raise ValueError(f"mmap byte count mismatch: expected {expected_bytes}, got {path.stat().st_size}")
    log(f"Input: {shape[0]:,} frames x {shape[1]:,} features; {expected_bytes/2**30:.3f} GiB")
    log(f"Frames per segment = {int(counts.iloc[0])}; per independent run = {int(counts.iloc[0])*20}")
    # Optional cross-check against the original scored rows.
    old = folder/"contact_pca_scores.csv.gz"
    if old.exists():
        old_meta = pd.read_csv(old,usecols=required)
        if not meta[required].equals(old_meta[required]):
            raise ValueError("Old PCA score metadata does not match mmap metadata.")
        log("Old PCA score metadata matches.")
    return np.memmap(path,dtype="<f4",mode="r",shape=shape,order="C"), meta, features

def covariance_pca(x, batch, out):
    n,p = x.shape
    mean = np.zeros(p,dtype=np.float64)
    for start in range(0,n,batch):
        block = np.asarray(x[start:start+batch])
        if not np.isfinite(block).all():
            raise ValueError(f"Nonfinite contact entries at row {start}")
        if block.min() < -1e-6 or block.max() > 1.000001:
            raise ValueError(f"Contact entries outside [0,1] at row {start}")
        mean += block.sum(axis=0,dtype=np.float64)
    mean /= n
    log("PCA mean computed; accumulating centered covariance (float64, upper triangle).")
    cov = np.zeros((p,p),dtype=np.float64,order="F")
    for i,start in enumerate(range(0,n,batch)):
        block = np.asarray(x[start:start+batch],dtype=np.float64)
        block -= mean
        cov = dsyrk(alpha=1.0,a=block.T,beta=1.0,c=cov,lower=0,trans=0,overwrite_c=1)
        if i%5==0 or start+batch>=n:
            log(f"Covariance: {min(start+batch,n):,}/{n:,} rows")
    cov /= (n-1)
    total_var = float(np.trace(cov))
    if total_var <= 0:
        raise ValueError("Nonpositive total variance.")
    log("Solving symmetric eigensystem; this step may take several minutes.")
    eigval,eigvec = eigh(cov,lower=False,overwrite_a=True,check_finite=False,driver="evd")
    del cov
    eigval = eigval[::-1]
    if eigval[-1] < -max(1e-10,eigval[0]*1e-8):
        raise ValueError("Covariance has unexpectedly negative eigenvalues.")
    eigval = np.maximum(eigval,0.0)
    ratios = eigval/total_var
    cumulative = np.cumsum(ratios)
    if not np.isclose(cumulative[-1],1.0,rtol=1e-6,atol=1e-8):
        raise ValueError("PCA trace/variance consistency check failed.")
    dims = {f"PC{int(t*100)}":int(np.searchsorted(cumulative,t)+1) for t in (0.5,0.7,0.8,0.9)}
    dmax = max(dims.values())
    keep = max(dmax,min(10,p))
    components = eigvec[:,::-1][:,:keep].T.copy()
    del eigvec
    # Deterministic sign convention; a PC's sign does not change distances.
    maxpos = np.argmax(np.abs(components),axis=1)
    components *= np.where(components[np.arange(keep),maxpos]<0,-1,1)[:,None]
    ev = pd.DataFrame({"PC":np.arange(1,p+1),"explained_variance":eigval,
                       "explained_variance_ratio":ratios,
                       "cumulative_explained_variance_ratio":cumulative})
    ev.to_csv(out/"contact_pca_explained_variance.csv",index=False)
    pd.DataFrame([{"space":k,"n_components":v,"actual_variance":cumulative[v-1]}
                  for k,v in dims.items()]).to_csv(out/"pca_variance_thresholds.csv",index=False)
    np.savez_compressed(out/"highdim_pca_model.npz",mean=mean,components=components,
                        explained_variance=eigval[:keep],explained_variance_ratio=ratios[:keep],
                        total_variance=total_var)
    scores = np.lib.format.open_memmap(out/"highdim_scores.npy",mode="w+",dtype=np.float32,
                                        shape=(n,keep))
    log(f"PCA thresholds: {dims}; PC1={100*ratios[0]:.3f}% PC2={100*ratios[1]:.3f}%")
    for start in range(0,n,batch):
        scores[start:start+batch] = (np.asarray(x[start:start+batch],dtype=np.float64)-mean)@components.T
        if start%(batch*10)==0 or start+batch>=n:
            log(f"Projection: {min(start+batch,n):,}/{n:,} rows")
    scores.flush()
    # Numerical check in projected space.
    score_var = np.var(scores[:,:keep],axis=0,dtype=np.float64,ddof=1)
    if not np.allclose(score_var,eigval[:keep],rtol=2e-5,atol=1e-8):
        raise ValueError("Projected variance differs from PCA eigenspectrum.")
    return scores,dims,ev

def exact_kw(values):
    """Exact Kruskal-Wallis permutation of four labelled groups of 3."""
    values=np.asarray(values,dtype=float)
    if len(values)!=12:
        raise ValueError("Expected 12 independent replicate statistics.")
    ranks=rankdata(values,method="average")
    _,tie=np.unique(values,return_counts=True)
    correction=1-np.sum(tie**3-tie)/(12**3-12)
    if correction<=0:
        return 0.,1.,15400
    def rsum(g):
        return sum(ranks[i] for i in g)
    obs=sum(rsum(range(i,i+3))**2 for i in range(0,12,3))
    total=ge=0
    ids=set(range(12))
    # Unlabelled partitions are sufficient because H is label-invariant.
    for a0 in itertools.combinations(range(1,12),2):
        a=(0,)+a0
        rest=sorted(ids-set(a))
        for b0 in itertools.combinations(rest[1:],2):
            b=(rest[0],)+b0
            rest2=sorted(set(rest)-set(b))
            for c0 in itertools.combinations(rest2[1:],2):
                c=(rest2[0],)+c0
                d=tuple(set(rest2)-set(c))
                score=sum(rsum(g)**2 for g in (a,b,c,d))
                total+=1
                ge+=score>=obs-1e-10
    h=(12/(12*13)*obs/3-3*13)/correction
    return float(max(h,0)),ge/total,total

def cluster_analysis(scores,meta,dims,ev,out,seed):
    configs=[(space,dim,200) for space,dim in dims.items()]
    configs += [("PC90",dims["PC90"],k) for k in (100,500)]
    # Low-dimensional clustering under the same K is the direct dimensionality control.
    configs = [("PC1-PC2",2,200)] + configs
    runs_arr=meta.run.to_numpy()
    cycle_arr=meta.cycle.to_numpy()
    run_masks={r:runs_arr==r for rs in RUNS.values() for r in rs}
    assignments=meta.copy()
    all_final=[]; all_support=[]; all_cycles=[]; all_overlap=[]; all_clusters=[]
    for space,d,k in configs:
        tag=f"{space}_K{k}"
        log(f"Clustering {tag}: {d} PC(s), {k} clusters")
        data=np.ascontiguousarray(scores[:,:d],dtype=np.float32)
        # Whole pooled dataset, equal number of frames per replicate.
        model=MiniBatchKMeans(n_clusters=k,batch_size=2048,n_init=3,
                              max_iter=200,max_no_improvement=20,
                              random_state=seed)
        labels=model.fit_predict(data)
        if len(np.unique(labels))!=k:
            raise ValueError(f"{tag}: fewer than {k} occupied pooled clusters; cannot compare fixed-K coverage.")
        np.save(out/f"centers_{tag}.npy",model.cluster_centers_)
        assignments[tag]=labels
        pooled=np.bincount(labels,minlength=k)
        for cid,count in enumerate(pooled):
            all_clusters.append({"space":space,"n_components":d,"k":k,"cluster_id":cid,
                                 "pooled_frames":int(count)})
        robust={}
        for st,rs in RUNS.items():
            for rep,r in enumerate(rs,1):
                mask=run_masks[r]
                counts=np.bincount(labels[mask],minlength=k)
                robust[r]=counts>=THRESHOLD
                nrob=int(robust[r].sum())
                common={"space":space,"n_components":d,"k":k,"strategy":st,
                        "run":r,"replicate":rep}
                all_final.append({**common,"n_frames":int(mask.sum()),
                    "occupied_clusters":int((counts>0).sum()),
                    "robust_clusters":nrob,"robust_coverage_pct":100*nrob/k})
                cumulative=np.zeros(k,dtype=int)
                snapshots={}
                for cyc in range(1,21):
                    old=cumulative>=THRESHOLD
                    m=mask & (cycle_arr==cyc)
                    cumulative+=np.bincount(labels[m],minlength=k)
                    now=cumulative>=THRESHOLD
                    snapshots[cyc]=int(now.sum())
                    all_cycles.append({**common,"cycle":cyc,
                        "restart_budget_us":cyc*0.2,"n_frames":int((mask & (cycle_arr<=cyc)).sum()),
                        "robust_clusters":int(now.sum()),"robust_coverage_pct":100*now.sum()/k,
                        "new_robust_clusters":int((now & ~old).sum())})
                all_final[-1]["new_robust_clusters_cycles_16_20"]=snapshots[20]-snapshots[15]
            support=np.stack([robust[r] for r in rs]).sum(axis=0)>=2
            all_support.append({"space":space,"n_components":d,"k":k,"strategy":st,
                "replicate_supported_clusters":int(support.sum()),
                "replicate_supported_coverage_pct":100*support.sum()/k})
            for a,b in itertools.combinations(rs,2):
                union=int((robust[a]|robust[b]).sum())
                inter=int((robust[a]&robust[b]).sum())
                all_overlap.append({"space":space,"n_components":d,"k":k,"strategy":st,
                   "run_a":a,"run_b":b,"intersection":inter,"union":union,
                   "jaccard":inter/union if union else np.nan})
        log(f"Finished {tag}; pooled cluster count = {len(np.unique(labels))}")
    final=pd.DataFrame(all_final)
    support=pd.DataFrame(all_support)
    cycles=pd.DataFrame(all_cycles)
    final.to_csv(out/"highdim_coverage_by_run.csv",index=False)
    support.to_csv(out/"highdim_replicate_supported_states.csv",index=False)
    cycles.to_csv(out/"highdim_coverage_by_cycle.csv",index=False)
    pd.DataFrame(all_overlap).to_csv(out/"highdim_jaccard_overlap.csv",index=False)
    pd.DataFrame(all_clusters).to_csv(out/"highdim_pooled_cluster_sizes.csv",index=False)
    assignments.to_csv(out/"highdim_cluster_assignments.csv.gz",index=False,compression="gzip")
    summary=final.groupby(["space","n_components","k","strategy"],sort=False).agg(
        mean_robust_coverage_pct=("robust_coverage_pct","mean"),
        sd_robust_coverage_pct=("robust_coverage_pct","std"),
        mean_new_clusters_last5=("new_robust_clusters_cycles_16_20","mean"),
        sd_new_clusters_last5=("new_robust_clusters_cycles_16_20","std")).reset_index()
    summary.merge(support,on=["space","n_components","k","strategy"]).to_csv(
        out/"highdim_strategy_summary.csv",index=False)
    primary=final.query("space == 'PC90' and k == 200")
    values=[float(primary.loc[primary.run==r,"robust_coverage_pct"].iloc[0])
            for rs in RUNS.values() for r in rs]
    h,p,num=exact_kw(values)
    pd.DataFrame([{"space":"PC90","k":200,"kruskal_wallis_H":h,"exact_permutation_p":p,
                   "n_unlabelled_partitions":num,"n_labelled_assignments":num*24 if num else 369600,
                   "note":"Primary contrast only; all dimension/K checks descriptive."}]).to_csv(
        out/"highdim_primary_statistics.csv",index=False)
    return final,support,cycles,summary

def figures(ev,final,support,cycles,summary,out,dpi):
    def save(fig,name):
        fig.tight_layout()
        fig.savefig(out/f"{name}.png",dpi=dpi,bbox_inches="tight")
        fig.savefig(out/f"{name}.pdf",bbox_inches="tight")
        plt.close(fig)
    x=ev.PC.to_numpy()
    y=ev.cumulative_explained_variance_ratio.to_numpy()*100
    fig,ax=plt.subplots(figsize=(6.3,4))
    imax=np.searchsorted(y,95)+1
    ax.plot(x[:imax],y[:imax],color="#3b6b9d",lw=2)
    for t in [50,70,80,90]:
        idx=np.searchsorted(y,t)
        ax.axhline(t,c="0.7",ls="--",lw=.8)
        ax.scatter(x[idx],y[idx],color="#e07a37",zorder=3)
        ax.annotate(f"{x[idx]} PCs",(x[idx],y[idx]),xytext=(4,-14),textcoords="offset points")
    ax.set(xlabel="Number of contact PCs",ylabel="Cumulative explained variance (%)",ylim=(0,102))
    save(fig,"highdim_PCA_scree")
    primary=final.query("space == 'PC90' and k == 200")
    supp=support.query("space == 'PC90' and k == 200")
    fig,axes=plt.subplots(1,2,figsize=(9.2,4))
    for i,(s,c) in enumerate(zip(RUNS,COLORS)):
        v=primary.loc[primary.strategy==s,"robust_coverage_pct"].to_numpy()
        axes[0].scatter(i+np.array([-.10,0,.10]),v,color=c,edgecolor="black",linewidth=.45,zorder=3)
        axes[0].errorbar(i,v.mean(),yerr=v.std(ddof=1),fmt="_",ms=18,color="black",capsize=4,zorder=4)
        val=int(supp.loc[supp.strategy==s,"replicate_supported_clusters"].iloc[0])
        axes[1].bar(i,val,color=c,edgecolor="black",linewidth=.5)
        axes[1].annotate(str(val),(i,val),xytext=(0,4),textcoords="offset points",ha="center")
    for ax in axes:
        ax.set_xticks(range(4),RUNS.keys(),rotation=20,ha="right")
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("Robust cluster coverage (%)")
    axes[1].set_ylabel("Replicate-supported clusters")
    axes[0].set_title("E  PC90")
    axes[1].set_title("F  PC90")
    axes[1].set_ylim(0, max(1,axes[1].get_ylim()[1]*1.1))
    save(fig,"highdim_Figure5EF_preliminary")
    fig,ax=plt.subplots(figsize=(7,4.5))
    p=cycles.query("space == 'PC90' and k == 200")
    for s,c in zip(RUNS,COLORS):
        sub=p[p.strategy==s]
        for _,run in sub.groupby("run"):
            ax.plot([0]+run.restart_budget_us.tolist(),[0]+run.robust_coverage_pct.tolist(),color=c,alpha=.3,lw=1)
        mu=sub.groupby("restart_budget_us").robust_coverage_pct.mean()
        ax.plot([0]+mu.index.tolist(),[0]+mu.tolist(),color=c,lw=2,label=s)
    ax.set(xlabel="Restart-only simulation budget (µs)",ylabel="Cumulative robust cluster coverage (%)",
           xlim=(0,4),ylim=(0,100))
    ax.legend(frameon=False)
    save(fig,"highdim_cumulative_coverage")
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for s,c in zip(RUNS,COLORS):
        q=summary[(summary.k==200)&(summary.strategy==s)].set_index("space").loc[
            ["PC1-PC2","PC50","PC70","PC80","PC90"]]
        axes[0].errorbar(range(5),q.mean_robust_coverage_pct,yerr=q.sd_robust_coverage_pct,
                         color=c,marker="o",capsize=3,label=s)
        q=summary[(summary.space=="PC90")&(summary.strategy==s)].sort_values("k")
        axes[1].errorbar(q.k,q.mean_robust_coverage_pct,yerr=q.sd_robust_coverage_pct,
                         color=c,marker="o",capsize=3,label=s)
    axes[0].set_xticks(range(5),["PC1–2","50%","70%","80%","90%"])
    axes[0].set_xlabel("PCA representation (K = 200)")
    axes[1].set_xlabel("Number of clusters (PC90)")
    axes[1].set_xticks([100,200,500])
    for ax in axes:
        ax.set_ylabel("Robust cluster coverage (%)")
        ax.set_ylim(0,100)
    axes[1].legend(frameon=False)
    save(fig,"highdim_sensitivity")

def main():
    a=args()
    if a.threads<1 or a.batch<1 or a.dpi<72:
        raise ValueError("threads, batch, and dpi must be positive.")
    inp=a.input.resolve()
    out=(a.output.resolve() if a.output else inp.parent/"contact_pca_highdim_revision")
    if out==inp:
        raise ValueError("Refusing to write to the original data directory.")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output already contains files: {out}; choose an empty --output.")
    out.mkdir(parents=True,exist_ok=True)
    t0=time.time()
    with threadpool_limits(limits=a.threads):
        x,meta,features=open_input(inp)
        if min(x.shape)<3:
            raise ValueError("Matrix is too small.")
        scores,dims,ev=covariance_pca(x,a.batch,out)
        # Named copies keep original publication outputs untouched. Compatible with
        # old Figure 5A-D plotting script if that script's DATA_DIR is changed.
        first10=pd.DataFrame(np.asarray(scores[:,:min(10,scores.shape[1])]),
                              columns=[f"PC{i+1}" for i in range(min(10,scores.shape[1]))])
        pd.concat([meta,first10],axis=1).to_csv(out/"contact_pca_scores.csv.gz",index=False,
                                              compression="gzip")
        final,support,cycles,summary=cluster_analysis(scores,meta,dims,ev,out,a.seed)
        figures(ev,final,support,cycles,summary,out,a.dpi)
        info={"shape":list(x.shape),"input_bytes":int(np.prod(x.shape))*4,
              "pca":"exact centered pooled covariance, unscaled, non-whitened",
              "covariance_batch_rows":a.batch,"cluster_method":"MiniBatchKMeans",
              "cluster_batch_size":2048,"cluster_n_init":3,"cluster_max_iter":200,
              "seed":a.seed,"threads":a.threads,"robust_min_frames":THRESHOLD,
              "replicate_support_min":2,"primary":"PC90, K=200",
              "threshold_components":dims,"shared_baseline_included":False,
              "frame_counts_per_run":meta.groupby("run").size().to_dict(),
              "numpy":np.__version__,"scipy":scipy.__version__,"sklearn":sklearn.__version__,
              "pandas":pd.__version__,"python":sys.version.split()[0],"platform":platform.platform(),
              "elapsed_seconds":round(time.time()-t0,1)}
        (out/"analysis_metadata.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    # Compact evidence package: excludes the potentially large model/scores/center arrays.
    zpath=out/"highdim_results.zip"
    with zipfile.ZipFile(zpath,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p.suffix in {".csv",".gz",".json",".pdf"}:
                z.write(p,p.name)
    log(f"Done: upload only {zpath} ({zpath.stat().st_size/2**20:.2f} MiB)")
    log("Do not delete the local PCA model or score array; keep for reproducibility.")

if __name__=="__main__":
    main()
