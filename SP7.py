#!/usr/bin/env python3
import os,glob,json,warnings,re
import numpy as np
import pandas as pd
from pathlib import Path
from skimage import io,filters,measure
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from scipy import stats
from collections import defaultdict
from esda.moran import Moran
from esda.geary import Geary
from libpysal.weights import W
import matplotlib.pyplot as plt  # add with your other imports
import argparse, sys
from math import log
SAVE_LOCAL_MAPS = True  # set False to disable map PNGs
MAP_PLOT_KIND = "hex"   # "hex" or "scatter"

_MGWR_OK=True
try:
    from mgwr.gwr import MGWR
    from mgwr.sel_bw import Sel_BW
except Exception:
    _MGWR_OK=False
ROOT_MARKERS="/fs/scratch/PAS2942/Alejandro/SP/TNBCShareData"
ROOT_LABELS="/fs/scratch/PAS2942/Alejandro/SP/TNBC_shareCellData"
OUTDIR="./SP_out_voronoi_mgwr"
POINT_GLOB="[Pp]oint*"
USE_THRESHOLD_GATE=True
ROBUST_CLIP=(1,99)
TOP_Q=5
PERMUTATIONS=199
# ==== FAST/SCALING TOGGLES ====
FAST_MODE = True                 # global fast mode
TOP_PREDICTORS = 6               # (1) cap number of z_* predictors
MAX_MARKERS = 8                # (3) e.g., 10 to smoke-test, or None for all
ONLY_IF_SA = True                # (4) run MGWR only if intensity shows spatial autocorr
MORAN_ALPHA = 0.05               # (4) significance gate for Moran/Geary
USE_GWR_FIRST = True             # (6) quickly fit GWR; skip MGWR if residuals lose SA
SKIP_MGWR_IF_GWR_SUFFICIENT = True  # (6) if GWR already removes residual SA, don’t run MGWR

# Make Moran/Geary cheaper in fast mode

# (5) Parallelization strategy — prefer Slurm array across points.
# If you still want in-script parallel for MGWR (advanced), set:
PARALLEL_MGWR_NJOBS = 0          # 0 or 1 = off; >1 uses joblib for MGWR fits only (optional)

np.random.seed(1337)
def ensure_dir(p):
    Path(p).mkdir(parents=True,exist_ok=True)
def robust_rescale(img,p_lo=1,p_hi=99):
    lo,hi=np.percentile(img,[p_lo,p_hi])
    if hi<=lo:return np.zeros_like(img,dtype=np.float32)
    x=np.clip(img,lo,hi);x=(x-lo)/(hi-lo)
    return x.astype(np.float32)
def per_cell_sparse_features(marker_img,label_img,use_threshold_gate=True,top_q=5):
    lab=label_img.astype(np.int32);mrk=marker_img.astype(np.float32);props=measure.regionprops(lab,intensity_image=mrk);recs=[]
    def gini(x):
        x=x.flatten().astype(np.float64)
        if x.size==0:return 0.0
        x=x-x.min()
        if np.allclose(x.sum(),0):return 0.0
        x=np.sort(x);n=x.size;cum=np.cumsum(x)
        return (n+1-2*np.sum(cum)/cum[-1])/n
    for p in props:
        cid=p.label;rr,cc=p.coords[:,0],p.coords[:,1];vals=mrk[rr,cc]
        if vals.size==0:recs.append([cid,0,0,0,0,0,0]);continue
        if use_threshold_gate:
            try:t=filters.threshold_li(vals)
            except Exception:t=filters.threshold_otsu(vals)
        else:t=0.0
        pm=vals>t;pv=vals[pm];pf=float(pm.mean());idn=float(np.maximum(pv-t,0).sum()) if pv.size else 0.0
        q=np.clip(top_q,0.1,50);k=max(1,int(np.ceil(vals.size*(q/100.0))));tmean=float(np.sort(vals)[-k:].mean())
        vmax=float(vals.max());gn=float(gini(vals))
        cell_mask=np.zeros_like(lab,dtype=bool);cell_mask[rr,cc]=True
        pos_global=np.zeros_like(lab,dtype=bool);pos_global[rr,cc]=pm
        blobs=measure.label(pos_global&cell_mask,connectivity=1);bc=int(blobs.max())
        recs.append([cid,pf,idn,tmean,vmax,gn,bc])
    cols=["cell_id","pos_frac","int_density",f"top{top_q}pct_mean","max_intensity","gini","blob_count"]
    df=pd.DataFrame(recs,columns=cols).set_index("cell_id")
    df["log1p_int_density"]=np.log1p(df["int_density"]) if df["int_density"].max()>0 else df["int_density"]
    df["sqrt_blob_count"]=np.sqrt(df["blob_count"].astype(np.float32))
    return df
def manual_aicc_from_residuals(residuals, n_params):
    # residuals on RAW y (log1p-intensity)
    r = np.asarray(residuals, dtype=float)
    r = r[np.isfinite(r)]
    n = len(r)
    if n <= (n_params + 1):
        return np.nan
    RSS = float(np.dot(r, r))
    aic  = n * np.log((RSS + 1e-12) / max(n, 1)) + 2 * n_params
    aicc = aic + (2 * n_params * (n_params + 1)) / max(n - n_params - 1, 1)
    return aicc

def fit_metrics(y_true, y_pred):
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    if m.sum() < 3:
        return np.nan, np.nan, np.nan
    yy = y_true[m].astype(float)
    yh = y_pred[m].astype(float)
    mse = float(np.mean((yh - yy)**2))
    mae = float(np.mean(np.abs(yh - yy)))
    r   = np.corrcoef(yy, yh)[0,1]
    r2  = float(r**2) if np.isfinite(r) else np.nan
    return mae, mse, r2
def induced_subgraph_W(W_full, kept_idx):
    """
    Build an induced subgraph of libpysal.W using a kept-index list/array
    mapping old indices -> [0..n_kept-1].
    """
    kept_idx = np.array(kept_idx, dtype=int)
    mapping = {old:i for i,old in enumerate(kept_idx)}
    neigh = {}
    wts   = {}
    for old in kept_idx:
        new_i = mapping[old]
        neighs_old = W_full.neighbors.get(old, [])
        weights_old = W_full.weights.get(old, [1.0]*len(neighs_old))
        neigh_new = []
        w_new     = []
        for j, w in zip(neighs_old, weights_old):
            if j in mapping:
                neigh_new.append(mapping[j])
                w_new.append(float(w))
        # ensure at least something to avoid degenerate W
        neigh[new_i] = neigh_new
        wts[new_i]   = w_new
    W_sub = W(neigh, wts)
    W_sub.transform = 'R'
    return W_sub

def moran_geary_on_residuals_sameW(residuals, W_full, kept_idx, permutations=PERMUTATIONS):
    """
    Compute Moran/Geary on residuals using the induced subgraph of the original W.
    """
    r = np.asarray(residuals, dtype=float)
    m = np.isfinite(r)
    if m.sum() < 3:
        return np.nan, np.nan, np.nan, np.nan
    kept_idx = np.array(kept_idx, dtype=int)
    kept_idx = kept_idx[m]  # only those with finite residuals
    r = r[m]
    # standardize residuals for SA tests
    z = (r - r.mean()) / (r.std() + 1e-8)
    if len(kept_idx) < 3:
        return np.nan, np.nan, np.nan, np.nan
    W_sub = induced_subgraph_W(W_full, kept_idx)
    mor = Moran(z, W_sub, permutations=permutations)
    gea = Geary(z, W_sub, permutations=permutations)
    return float(mor.I), float(mor.p_sim), float(gea.C), float(gea.p_sim)

def save_coeff_map(out_point, point, marker_name, df_betas, cell_table, coef_col, bandwidths=None):
    """
    Saves a simple coefficient map as a PNG using centroids.
    coef_col: string name of the coefficient column in df_betas (e.g., 'z_MorphScore' or 'intercept')
    """
    if coef_col not in df_betas.columns:
        return

    # Join centroids
    dfc = pd.DataFrame({"cell_id": cell_table.index.values,
                        "centroid_r": cell_table["centroid_r"].values,
                        "centroid_c": cell_table["centroid_c"].values})
    dfm = df_betas.merge(dfc, on="cell_id", how="left").dropna(subset=["centroid_r", "centroid_c", coef_col])
    if dfm.empty:
        return

    x = dfm["centroid_c"].values  # x <- column
    y = dfm["centroid_r"].values  # y <- row
    z = dfm[coef_col].values

    fig, ax = plt.subplots(figsize=(6, 5), dpi=150)
    if MAP_PLOT_KIND == "hex":
        hb = ax.hexbin(x, y, C=z, gridsize=60)
        cbar = fig.colorbar(hb, ax=ax)
    else:
        sc = ax.scatter(x, y, c=z, s=6, alpha=0.9)
        cbar = fig.colorbar(sc, ax=ax)

    title = f"{point} · {marker_name} · β[{coef_col}]"
    if bandwidths is not None:
        title += f" · bw={bandwidths}"
    ax.set_title(title)
    ax.set_xlabel("centroid_c")
    ax.set_ylabel("centroid_r")
    ax.invert_yaxis()  # image-like orientation
    ax.set_aspect("equal")

    out_png = os.path.join(out_point, f"{point}__{marker_name}__beta_{coef_col}.png")
    plt.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)

def morphology_shape_features(label_img):
    lab = label_img.astype(np.int32)
    props = measure.regionprops(lab)
    recs = []
    for p in props:
        recs.append([
            p.label,
            float(p.area),
            float(p.perimeter),
            float(p.eccentricity),
            float(p.solidity),
            float(p.extent),
            float(p.equivalent_diameter)
        ])
    df = pd.DataFrame(recs, columns=[
        "cell_id","area","perimeter","eccentricity","solidity","extent","eqdiam"
    ]).set_index("cell_id")

    # z-scores for morph predictors
    X = df.values
    Xs = StandardScaler().fit_transform(X)
    # PCA(1) for MorphScore
    morphscore = PCA(n_components=1, random_state=1337).fit(Xs).transform(Xs)[:,0]
    df["MorphScore"] = morphscore
    for i, c in enumerate(["area","perimeter","eccentricity","solidity","extent","eqdiam"]):
        df[f"z_{c}"] = Xs[:, i]

    # Anchor MorphScore sign to correlate positively with area
    # (so higher MorphScore == larger cells, globally consistent)
    s = np.sign(np.corrcoef(df["MorphScore"], df["area"])[0,1])
    if np.isfinite(s) and s < 0:
        df["MorphScore"] = -df["MorphScore"]

    # Also provide a z_MorphScore predictor (standardized)
    zM = (df["MorphScore"] - df["MorphScore"].mean())/(df["MorphScore"].std()+1e-8)
    df["z_MorphScore"] = zM.astype(np.float32)

    return df

def align_by_cell_id(ref_ids,df):
    return df.reindex(ref_ids)
def centroid_graph(cents,mode="delaunay",k=8):
    n=len(cents);neighbors={i:[] for i in range(n)};weights={i:[] for i in range(n)}
    if n<=1:
        Wg=W({0:[]});Wg.transform='R';return Wg
    if mode=="delaunay":
        from scipy.spatial import Delaunay
        try:
            tri=Delaunay(cents[:,::-1]);es=set()
            for s in tri.simplices:
                s=sorted(list(s));es.update({(s[0],s[1]),(s[0],s[2]),(s[1],s[2])})
            for i,j in es:
                neighbors[i].append(j);weights[i].append(1.0)
                neighbors[j].append(i);weights[j].append(1.0)
        except Exception:
            mode="knn"
    if mode=="knn":
        nbrs=NearestNeighbors(n_neighbors=min(k+1,n)).fit(cents);_,ind=nbrs.kneighbors(cents)
        for i in range(n):
            for j in ind[i,1:]:
                j=int(j);neighbors[i].append(j);weights[i].append(1.0);neighbors[j].append(i);weights[j].append(1.0)
    deg=np.array([len(neighbors[i]) for i in range(n)])
    if np.any(deg==0) and n>1:
        nbrs=NearestNeighbors(n_neighbors=2).fit(cents);_,ind=nbrs.kneighbors(cents)
        for i in np.where(deg==0)[0]:
            j=int(ind[i,1]);neighbors[i].append(j);weights[i].append(1.0);neighbors[j].append(i);weights[j].append(1.0)
    Wg=W(neighbors,weights);Wg.transform='R'
    return Wg
def compute_moran_geary(vector,W_obj,permutations=999):
    good=~np.isnan(vector)
    if good.sum()<3:return np.nan,np.nan,np.nan,np.nan
    x=vector[good]
    if np.std(x)<1e-8:return np.nan,np.nan,np.nan,np.nan
    idx=np.where(good)[0];m={old:new for new,old in enumerate(idx)}
    neigh={m[i]:[m[j] for j in W_obj.neighbors[i] if j in m] for i in idx}
    wts={m[i]:[W_obj.weights[i][k] for k,j in enumerate(W_obj.neighbors[i]) if j in m] for i in idx}
    if any(len(neigh[i])==0 for i in neigh):return np.nan,np.nan,np.nan,np.nan
    W_sub=W(neigh,wts);W_sub.transform='R'
    z=(x-x.mean())/(x.std()+1e-8)
    mor=Moran(z,W_sub,permutations=permutations);gea=Geary(z,W_sub,permutations=permutations)
    return float(mor.I),float(mor.p_sim),float(gea.C),float(gea.p_sim)
def correlations_and_errors(x,y):
    g=~(np.isnan(x)|np.isnan(y))
    if g.sum()<3:return np.nan,np.nan,np.nan,np.nan
    xx,yy=x[g],y[g];rp,_=stats.pearsonr(xx,yy);rs,_=stats.spearmanr(xx,yy);mse=float(np.mean((xx-yy)**2));mae=float(np.mean(np.abs(xx-yy)))
    return float(rp),float(rs),mse,mae

def run_mgwr(coords_rc, X, y, Wg=None, permutations=999):
    """
    MGWR fit with:
      - RAW y (log1p intensity) for likelihood-scale residuals
      - standardized X
      - version-safe bandwidth selection
      - residual Moran/Geary computed on SAME W (if Wg provided)
      - manual AICc on RAW y residuals
      - returns predictions/metrics; also keeps standardized-pred residuals for continuity
    """
    if not _MGWR_OK:
        return {"mgwr_available": False}

    # coords_rc is (r,c) -> MGWR expects (x,y) = (c,r)
    coords = np.column_stack([coords_rc[:, 1], coords_rc[:, 0]])

    # Edge cases
    if X is None or X.size == 0 or X.shape[1] == 0:
        return {"mgwr_available": True, "skipped_reason": "no_predictors"}

    # Standardize X; KEEP y RAW (likelihood scale)
    Xs = StandardScaler().fit_transform(X)
    y_raw = y.astype(float)

    m = ~np.isnan(y_raw) & (~np.isnan(Xs).any(axis=1)) & np.isfinite(coords).all(axis=1)
    if m.sum() < max(30, Xs.shape[1] + 10):
        return {"mgwr_available": True, "skipped_reason": "too_few_cells"}

    coords_m = coords[m]
    Xs_m = Xs[m]
    ys_m = y_raw[m].reshape(-1, 1)

    try:
        from mgwr.gwr import MGWR
        from mgwr.sel_bw import Sel_BW

        # version-safe bandwidth selection
        bw_obj = Sel_BW(coords_m, ys_m, Xs_m, multi=True)
        bw = bw_obj.search()
        if hasattr(bw, "bw"):
            bw = bw.bw

        model = MGWR(coords_m, ys_m, Xs_m, bw=bw)
        res = model.fit(max_iter=60, tol=1e-4, verbose=True)

        # Predictions/residuals on RAW scale
        yhat = res.predy.flatten()
        resid = ys_m.flatten() - yhat

        # Manual AICc on RAW residuals
        def _aicc(resid_vec, k):
            r = resid_vec[np.isfinite(resid_vec)]
            n = len(r)
            if n <= k + 1:
                return np.nan
            RSS = float(np.dot(r, r))
            aic  = n * np.log((RSS + 1e-12) / max(n, 1)) + 2 * k
            aicc = aic + (2 * k * (k + 1)) / max(n - k - 1, 1)
            return aicc

        aicc_manual = _aicc(resid, k=Xs_m.shape[1] + 1)

        # Residual SA on SAME W (if provided): expand to full-length vector aligned to original cells
        if Wg is not None:
            resid_full = np.full(len(y_raw), np.nan, dtype=float)
            resid_full[np.where(m)[0]] = resid
            I, Ip, C, Cp = compute_moran_geary(resid_full, Wg, permutations=permutations)
        else:
            # fallback: small kNN graph on used subset
            nn = NearestNeighbors(n_neighbors=min(9, len(coords_m))).fit(coords_m)
            _, ind = nn.kneighbors(coords_m)
            neigh = {i: [int(j) for j in ind[i, 1:]] for i in range(len(coords_m))}
            Wk = W(neigh); Wk.transform = 'R'
            I, Ip, C, Cp = compute_moran_geary(resid, Wk, permutations=permutations)

        # Metrics on RAW scale
        good = np.isfinite(ys_m.flatten()) & np.isfinite(yhat)
        if good.sum() >= 3:
            yy, yh = ys_m.flatten()[good], yhat[good]
            mse = float(np.mean((yh - yy)**2))
            mae = float(np.mean(np.abs(yh - yy)))
            r = np.corrcoef(yy, yh)[0,1]
            r2 = float(r**2) if np.isfinite(r) else np.nan
        else:
            mae = mse = r2 = np.nan

        # For continuity: standardized y residuals/preds (optional fields)
        y_mean, y_std = np.nanmean(y_raw[m]), np.nanstd(y_raw[m]) + 1e-8
        ys_std = (ys_m.flatten() - y_mean) / y_std
        pred_std = (yhat - y_mean) / y_std
        resid_std = ys_std - pred_std

        out = {
            "mgwr_available": True,
            "bandwidths": [int(b) for b in (bw if isinstance(b, (list, tuple, np.ndarray)) else [bw])],
            "idx_used": list(np.where(m)[0].astype(int)),
            "betas": res.Betas.tolist(),
            "local_R2": (res.localR2.flatten().tolist() if hasattr(res, "localR2") else []),
            # RAW-scale metrics
            "MAE_raw": mae,
            "MSE_raw": mse,
            "R2_raw": r2,
            "AICc_manual": aicc_manual,
            "resid_moran_I": I,
            "resid_moran_p": Ip,
            "resid_geary_C": C,
            "resid_geary_p": Cp,
            # For continuity with previous outputs (standardized)
            "pred": pred_std.tolist(),
            "resid": resid_std.tolist(),
            "n_used": int(len(ys_m)),
            "p": int(Xs_m.shape[1]),
        }
        return out

    except Exception as e:
        return {"mgwr_available": True, "skipped_reason": f"mgwr_failed: {e.__class__.__name__}: {e}"}


def find_label_path_for_point(point_name,labels_root):
    m=re.search(r'[Pp]oint\s*(\d+)',point_name)
    if not m:return None
    pid=int(m.group(1))
    cands=[]
    for ext in ("tif","tiff"):
        for pre in ("p","P"):
            for mid in ("_labeledcellData","_labeledcelldata"):
                cands.append(os.path.join(labels_root,f"{pre}{pid}{mid}.{ext}"))
    for p in cands:
        if os.path.exists(p):return p
    hits=[]
    for fn in os.listdir(labels_root):
        if fn.lower().endswith((".tif",".tiff")) and re.search(rf'(^|_)p?{pid}(_|[^0-9])',fn,re.IGNORECASE) and re.search(r'labeled',fn,re.IGNORECASE):
            hits.append(os.path.join(labels_root,fn))
    if hits:
        hits.sort();return hits[0]
    return None

def process_point(point_dir, labels_root, out_root):
    # ---- knobs (use global overrides if present) ----
    TOP_PREDICTORS = globals().get("TOP_PREDICTORS", 6)
    MAX_MARKERS = globals().get("MAX_MARKERS", None)
    USE_GWR_FIRST = globals().get("USE_GWR_FIRST", True)
    SKIP_MGWR_IF_GWR_SUFFICIENT = globals().get("SKIP_MGWR_IF_GWR_SUFFICIENT", True)
    MORAN_ALPHA = globals().get("MORAN_ALPHA", 0.05)
    SINGLE_PREDICTOR = globals().get("SINGLE_PREDICTOR", False)  # True => z_MorphScore only
    PERMUTATIONS = globals().get("PERMUTATIONS", 99)

    # --- Identify point & outputs ---
    point = os.path.basename(point_dir.rstrip("/"))
    out_point = os.path.join(out_root, point)
    ensure_dir(out_point)

    # --- Load labels for this point ---
    label_path = find_label_path_for_point(point, labels_root)
    if not label_path:
        print(f"[skip] {point}: no labels found in {labels_root}")
        return None

    labels = io.imread(label_path)
    if labels.ndim > 2:
        labels = labels.squeeze()
    labels = labels.astype(np.int32)

    # --- Cell geometry & graph ---
    props = measure.regionprops(labels)
    cell_ids = np.array([p.label for p in props], dtype=int)
    cents = np.array([p.centroid for p in props], dtype=np.float64)  # (r,c)
    Wg = centroid_graph(cents, mode="delaunay", k=8)
    deg = np.array([len(Wg.neighbors[i]) for i in range(len(cell_ids))])
    print(f"[graph] {point} n={len(cell_ids)} deg_mean={deg.mean():.2f} iso={(deg==0).sum()}")

    # --- Morphology features (incl. MorphScore and z_* predictors) ---
    morph_df = morphology_shape_features(labels)
    morph_df = align_by_cell_id(cell_ids, morph_df)

    # --- Initialize per-cell table (will append per-marker features) ---
    cell_table = pd.DataFrame(index=cell_ids)
    cell_table["centroid_r"] = cents[:, 0]
    cell_table["centroid_c"] = cents[:, 1]
    cell_table = cell_table.join(morph_df, how="left")

    # --- Collect marker paths ---
    marker_paths = sorted(
        glob.glob(os.path.join(point_dir, "*.tif")) +
        glob.glob(os.path.join(point_dir, "*.tiff"))
    )
    if MAX_MARKERS is not None:
        try:
            marker_paths = marker_paths[:int(MAX_MARKERS)]
        except Exception:
            pass

    if not marker_paths:
        print(f"[warn] {point}: no marker tifs")
        cell_table.to_csv(os.path.join(out_point, f"{point}__cell_table.csv"))
        with open(os.path.join(out_point, f"{point}__marker_stats.json"), "w") as f:
            json.dump({}, f, indent=2)
        pd.DataFrame([]).to_csv(os.path.join(out_point, f"{point}__marker_summary.csv"), index=False)
        with open(os.path.join(out_point, f"{point}__overall_summary.json"), "w") as f:
            json.dump({"n_markers": 0}, f, indent=2)
        print(f"[OK] {point}: cells={len(cell_ids)} markers=0 -> {out_point}")
        return out_point

    print(f"[point] {point} with {len(marker_paths)} markers")

    # Local helper: manual AICc
    def _aicc_from_resid(resid, k):
        r = resid[np.isfinite(resid)]
        n = len(r)
        if n <= k + 1:
            return np.nan
        RSS = float(np.dot(r, r))
        aic  = n*np.log((RSS + 1e-12)/max(n,1)) + 2*k
        aicc = aic + (2*k*(k+1))/max(n-k-1,1)
        return aicc

    # Local helper: metrics
    def _metrics(y_true, y_pred):
        msk = np.isfinite(y_true) & np.isfinite(y_pred)
        if msk.sum() < 3:
            return np.nan, np.nan, np.nan
        yy, yh = y_true[msk], y_pred[msk]
        mse = float(np.mean((yh - yy)**2))
        mae = float(np.mean(np.abs(yh - yy)))
        r = np.corrcoef(yy, yh)[0,1] if msk.sum() > 2 else np.nan
        r2 = float(r**2) if np.isfinite(r) else np.nan
        return mae, mse, r2

    per_marker_stats = {}
    for mi, mp in enumerate(marker_paths, 1):
        name = os.path.splitext(os.path.basename(mp))[0]
        print(f"[marker] {point} {mi}/{len(marker_paths)} :: {name}")

        # Load & normalize marker image
        img = io.imread(mp).squeeze().astype(np.float32)
        img = robust_rescale(img, *ROBUST_CLIP)

        # Per-cell sparse/inequality features for this marker
        feats = per_cell_sparse_features(
            img, labels,
            use_threshold_gate=USE_THRESHOLD_GATE,
            top_q=TOP_Q
        )
        feats = align_by_cell_id(cell_ids, feats)

        # Attach per-cell features
        for col in feats.columns:
            cell_table[f"{name}__{col}"] = feats[col].values

        # Response vector for SA/regression (RAW y: log1p intensity)
        yvec = feats["log1p_int_density"].values

        # Init stats dict
        per_marker_stats[name] = {}

        # Global SA on intensity (same W, function builds induced subgraph internally)
        I, Ip, C, Cp = compute_moran_geary(yvec, Wg, permutations=PERMUTATIONS)
        per_marker_stats[name].update({
            "n_cells": int(np.isfinite(yvec).sum()),
            "moran_I_on_log1p_int_density": I,
            "moran_p": Ip,
            "geary_C_on_log1p_int_density": C,
            "geary_p": Cp
        })

        # Marker-level summaries of inequality features
        for k in [
            "pos_frac","int_density",f"top{TOP_Q}pct_mean","max_intensity",
            "gini","blob_count","log1p_int_density","sqrt_blob_count"
        ]:
            try:
                per_marker_stats[name][f"mean_{k}"] = float(np.nanmean(feats[k].values))
                per_marker_stats[name][f"std_{k}"]  = float(np.nanstd(feats[k].values))
            except Exception:
                per_marker_stats[name][f"mean_{k}"] = np.nan
                per_marker_stats[name][f"std_{k}"]  = np.nan

        # Predictors
        pred_cols_all = [c for c in cell_table.columns if c.startswith("z_")]
        if SINGLE_PREDICTOR:
            pred_cols = ["z_MorphScore"] if "z_MorphScore" in pred_cols_all else []
        else:
            pred_cols = pred_cols_all[:int(TOP_PREDICTORS)] if TOP_PREDICTORS else pred_cols_all
        X = cell_table[pred_cols].values if len(pred_cols) else np.empty((len(cell_table), 0))

        # ---------- OLS baseline (RAW y; x standardized only) ----------
        morphscore_raw = cell_table["MorphScore"].values
        g_ols = ~(np.isnan(yvec) | np.isnan(morphscore_raw))
        if g_ols.sum() >= 10:
            x = morphscore_raw[g_ols].astype(float)
            y = yvec[g_ols].astype(float)
            x_mu, x_sd = np.nanmean(x), np.nanstd(x) + 1e-8
            xs = (x - x_mu) / x_sd
            y_mu = np.nanmean(y)
            b = float(np.dot(xs, y - y_mu) / (np.dot(xs, xs) + 1e-8))
            a = float(y_mu)  # xs is mean-centered
            # Predict all cells where MorphScore is finite
            xs_full = (morphscore_raw - x_mu) / x_sd
            yhat_ols = a + b * xs_full
            resid_ols = yvec - yhat_ols
            # Metrics & AICc (k=2)
            ols_mae, ols_mse, ols_r2 = _metrics(yvec, yhat_ols)
            per_marker_stats[name]["OLS_MAE_raw"] = ols_mae
            per_marker_stats[name]["OLS_MSE_raw"] = ols_mse
            per_marker_stats[name]["OLS_R2_raw"]  = ols_r2
            per_marker_stats[name]["OLS_AICc_manual"] = _aicc_from_resid(resid_ols[g_ols], k=2)
            # Residual SA on SAME W
            I_r, Ip_r, C_r, Cp_r = compute_moran_geary(resid_ols, Wg, permutations=PERMUTATIONS)
            per_marker_stats[name]["OLS_resid_moran_I"] = I_r
            per_marker_stats[name]["OLS_resid_moran_p"] = Ip_r
            per_marker_stats[name]["OLS_resid_geary_C"] = C_r
            per_marker_stats[name]["OLS_resid_geary_p"] = Cp_r
        else:
            per_marker_stats[name]["OLS_MAE_raw"] = np.nan
            per_marker_stats[name]["OLS_MSE_raw"] = np.nan
            per_marker_stats[name]["OLS_R2_raw"]  = np.nan
            per_marker_stats[name]["OLS_AICc_manual"] = np.nan
            per_marker_stats[name]["OLS_resid_moran_I"] = np.nan
            per_marker_stats[name]["OLS_resid_moran_p"] = np.nan
            per_marker_stats[name]["OLS_resid_geary_C"] = np.nan
            per_marker_stats[name]["OLS_resid_geary_p"] = np.nan

        # ---------- Ridge-OLS baseline (global; RAW y; MorphScore only) ----------
        try:
            from sklearn.linear_model import RidgeCV
            ridge_mae = ridge_mse = ridge_r2 = ridge_aicc = np.nan
            ridge_msg = ""
            if g_ols.sum() >= 10:
                x_tr = xs.reshape(-1,1)  # use the standardized MorphScore from OLS block
                y_tr = y
                model = RidgeCV(alphas=np.logspace(-3,3,13), fit_intercept=True)
                model.fit(x_tr, y_tr)
                # predict for all where MorphScore is finite
                xs_full2 = ((morphscore_raw - x_mu) / x_sd).reshape(-1,1)
                yhat_ridge = model.predict(xs_full2).astype(float)
                resid_ridge = yvec - yhat_ridge
                ridge_mae, ridge_mse, ridge_r2 = _metrics(yvec, yhat_ridge)
                ridge_aicc = _aicc_from_resid(resid_ridge[g_ols], k=2)  # intercept+coef
            per_marker_stats[name]["Ridge_MAE_raw"] = ridge_mae
            per_marker_stats[name]["Ridge_MSE_raw"] = ridge_mse
            per_marker_stats[name]["Ridge_R2_raw"]  = ridge_r2
            per_marker_stats[name]["Ridge_AICc_manual"] = ridge_aicc
        except Exception as _e:
            per_marker_stats[name]["Ridge_error"] = f"{_e.__class__.__name__}: {str(_e)[:120]}"

        # ---------- GWR (RAW y; X standardized; same W; version-safe bw) ----------
        run_gwr_this_marker = _MGWR_OK and X.shape[1] > 0
        gwr_locals = None
        if USE_GWR_FIRST and run_gwr_this_marker:
            try:
                from mgwr.gwr import GWR
                from mgwr.sel_bw import Sel_BW
                Xs = StandardScaler().fit_transform(X)
                y_raw = yvec.astype(float)
                m = ~np.isnan(y_raw) & (~np.isnan(Xs).any(axis=1))
                if m.sum() >= max(30, Xs.shape[1] + 10):
                    coords = np.column_stack([cents[:, 1], cents[:, 0]])[m]
                    Xm, ym = Xs[m], y_raw[m].reshape(-1, 1)
                    # version-safe bandwidth
                    bw_obj = Sel_BW(coords, ym, Xm, multi=False)
                    bw_g = bw_obj.search()
                    if hasattr(bw_g, "bw"):
                        bw_g = bw_g.bw
                    gwr_fit = GWR(coords, ym, Xm, bw=bw_g).fit()
                    yhat_gwr = gwr_fit.predy.flatten()
                    resid_gwr = ym.flatten() - yhat_gwr
                    mae, mse, r2 = _metrics(ym.flatten(), yhat_gwr)
                    per_marker_stats[name]["GWR_bw"] = int(bw_g)
                    per_marker_stats[name]["GWR_MAE_raw"] = mae
                    per_marker_stats[name]["GWR_MSE_raw"] = mse
                    per_marker_stats[name]["GWR_R2_raw"]  = r2
                    per_marker_stats[name]["GWR_AICc_manual"] = _aicc_from_resid(resid_gwr, k=Xm.shape[1] + 1)
                    # residual SA on SAME W (full-length)
                    resid_full = np.full(len(yvec), np.nan, dtype=float)
                    resid_full[np.where(m)[0]] = resid_gwr
                    I_g, Ip_g, C_g, Cp_g = compute_moran_geary(resid_full, Wg, permutations=PERMUTATIONS)
                    per_marker_stats[name]["GWR_resid_moran_I"] = I_g
                    per_marker_stats[name]["GWR_resid_moran_p"] = Ip_g
                    per_marker_stats[name]["GWR_resid_geary_C"] = C_g
                    per_marker_stats[name]["GWR_resid_geary_p"] = Cp_g

                    # ---- Bandwidth sweep stability (no new args) ----
                    # scale the selected bandwidth and refit; summarize ΔAICc and β-map correlations
                    bw_factors = [0.75, 1.0, 1.25, 1.5, 2.0]
                    aiccs = []
                    beta_corrs = []
                    ref_params = getattr(gwr_fit, "params", None)
                    # choose which beta to track for correlation
                    track_col = None
                    if len(pred_cols) >= 1:
                        if "z_MorphScore" in pred_cols:
                            track_col = pred_cols.index("z_MorphScore") + 1  # +1 for intercept at col 0
                        else:
                            track_col = 1  # first predictor
                    for f in bw_factors:
                        bw_try = max(2.0, float(bw_g) * float(f))
                        try:
                            gw = GWR(coords, ym, Xm, bw=bw_try).fit()
                            yhat_t = gw.predy.flatten()
                            resid_t = ym.flatten() - yhat_t
                            aiccs.append(_aicc_from_resid(resid_t, k=Xm.shape[1] + 1))
                            if ref_params is not None and hasattr(gw, "params") and track_col is not None:
                                p_ref = ref_params[:, track_col]
                                p_new = gw.params[:, track_col]
                                # correlate on finite overlap
                                mskc = np.isfinite(p_ref) & np.isfinite(p_new)
                                if mskc.sum() >= 3:
                                    beta_corrs.append(float(np.corrcoef(p_ref[mskc], p_new[mskc])[0,1]))
                        except Exception:
                            aiccs.append(np.nan)
                            beta_corrs.append(np.nan)
                    # summarize stability vs the f=1.0 fit
                    try:
                        idx_ref = bw_factors.index(1.0)
                    except ValueError:
                        idx_ref = None
                    median_abs_dAICc = np.nan
                    if idx_ref is not None and np.isfinite(aiccs[idx_ref]):
                        base = aiccs[idx_ref]
                        median_abs_dAICc = float(np.nanmedian([abs(ai - base) for ai in aiccs if np.isfinite(ai)]))
                    per_marker_stats[name]["BWsweep_median_abs_dAICc"] = median_abs_dAICc
                    per_marker_stats[name]["BWsweep_beta_corr_median"] = (float(np.nanmedian(beta_corrs)) 
                                                                          if len(beta_corrs) else np.nan)

                    gwr_locals = (gwr_fit, Xm, ym, coords, bw_g, pred_cols)

            except Exception as _e:
                per_marker_stats[name]["GWR_error"] = f"{_e.__class__.__name__}: {str(_e)[:180]}"
        else:
            per_marker_stats[name]["GWR_error"] = "no_predictors_or_mgwr_missing"

        # Baseline correlations/errors (for continuity with your prior outputs)
        rp, rs, mse0, mae0 = correlations_and_errors(cell_table["MorphScore"].values, yvec)
        per_marker_stats[name].update({
            "PCC_MorphScore_vs_marker": rp,
            "Spearman_MorphScore_vs_marker": rs,
            "MSE_MorphScore_vs_marker": mse0,
            "MAE_MorphScore_vs_marker": mae0
        })

    # --- Persist outputs ---
    cell_table.to_csv(os.path.join(out_point, f"{point}__cell_table.csv"))
    with open(os.path.join(out_point, f"{point}__marker_stats.json"), "w") as f:
        json.dump(per_marker_stats, f, indent=2)

    rows = []
    for k, v in per_marker_stats.items():
        row = {"marker": k}
        for kk, vv in v.items():
            row[kk] = vv
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(out_point, f"{point}__marker_summary.csv"), index=False)

    print(f"[OK] {point}: cells={len(cell_ids)} markers={len(marker_paths)} -> {out_point}")
    return out_point



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--point", default=None, help="Path to a single PointXX directory")
    parser.add_argument("--outdir", default=OUTDIR, help="Output root directory")
    parser.add_argument("--single-predictor", action="store_true",
                        help="Run GWR/MGWR with only z_MorphScore as predictor (fair OLS vs GWR).")
    args = parser.parse_args()
    globals()["args"] = args
    globals()["SINGLE_PREDICTOR"] = bool(args.single_predictor)
    ensure_dir(args.outdir)

    if args.point:
        # one-point mode (what SP3.sh expects)
        process_point(args.point, ROOT_LABELS, args.outdir)
    else:
        # fallback: multi-point mode (old behavior)
        points = sorted(glob.glob(os.path.join(ROOT_MARKERS, POINT_GLOB)))
        done = []
        for pdx in points:
            try:
                outp = process_point(pdx, ROOT_LABELS, args.outdir)
                if outp: done.append(outp)
            except Exception as e:
                print(f"[ERR] {os.path.basename(pdx)}: {e.__class__.__name__}: {e}")
        print(f"Completed {len(done)} / {len(points)} points")

if __name__ == "__main__":
    main()
