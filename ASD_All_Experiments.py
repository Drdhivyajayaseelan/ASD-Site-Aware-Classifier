"""
ASD paper: all experiments in ONE script.

Part A: ABIDE II DTI   (six CSV files in the working folder, "with site code" ones are used)
Part B: ABIDE I corpus callosum (the Pardoe zip, e.g. abide.cc.measurements.20150118.zip,
        in the working folder)

Run in Colab: paste into one cell, or upload this file and run   %run asd_all_experiments.py
Not tested by the author of this script. Check the first printed lines of each part
before trusting the rest (expected counts are printed next to the real ones).
"""
import glob, os, sys, subprocess, zipfile, time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

# ============================ SETTINGS ============================
RUN_DTI = True               # Part A
RUN_ABIDE1 = True            # Part B
RUN_QUANTUM_DTI = True       # slow: about 30 trainings per 10 seeds
RUN_QUANTUM_ABIDE1 = False   # very slow (20 sites x seeds); keep False unless needed
PERM_RF_ABIDE1 = False       # Random Forest permutations on ABIDE I are slow
N_PERM = 500                 # shuffled-label runs (smallest possible p is about 1/501)
N_SEEDS_DTI = 10
N_SEEDS_ABIDE1 = 3
RF_TREES = 200               # one setting everywhere
MODELS = ["LogReg", "SVM", "RF"]
# ==================================================================

np.random.seed(0)
T0 = time.time()


# ---------------------------- helpers ----------------------------
def per_site_zscore(X, g):
    """Standardize each site on its own (no labels used)."""
    Xn = X.copy()
    for s in np.unique(g):
        m = g == s
        Xn[m] = (X[m] - X[m].mean(axis=0)) / (X[m].std(axis=0) + 1e-9)
    return Xn


def make_model(name, pca_k):
    clf = {
        "LogReg": LogisticRegression(max_iter=1000),
        "SVM": SVC(kernel="rbf", C=1, gamma="scale"),
        "RF": RandomForestClassifier(n_estimators=RF_TREES, random_state=0, n_jobs=-1),
    }[name]
    steps = [("sc", StandardScaler())]
    if pca_k:
        steps.append(("pca", PCA(n_components=pca_k)))
    steps.append(("clf", clf))
    return Pipeline(steps)


def score(model, A):
    if hasattr(model, "decision_function"):
        return model.decision_function(A)
    return model.predict_proba(A)[:, 1]


def cv_scores(X, y, name, pca_k):
    out = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        m = make_model(name, pca_k).fit(X[tr], y[tr])
        out.append(roc_auc_score(y[te], score(m, X[te])))
    return np.array(out)


def loso_scores(X, y, g, name, pca_k):
    out, sites = [], []
    for tr, te in LeaveOneGroupOut().split(X, y, g):
        if len(np.unique(y[te])) < 2:      # a site with only one class has no AUC
            continue
        m = make_model(name, pca_k).fit(X[tr], y[tr])
        out.append(roc_auc_score(y[te], score(m, X[te])))
        sites.append(g[te][0])
    return np.array(out), sites


def classical_table(X0, y, g, tag, pca_k):
    print(f"\n===== {tag}: subjects {len(y)}, ASD {int(y.sum())}, "
          f"control {int((1 - y).sum())}, sites {len(np.unique(g))} =====")
    for mode in ["raw", "per-site z-score"]:
        X = X0 if mode == "raw" else per_site_zscore(X0, g)
        for name in MODELS:
            cv = cv_scores(X, y, name, pca_k)
            lo, _ = loso_scores(X, y, g, name, pca_k)
            print(f"{mode:17s} {name:7s} | 5-fold {cv.mean():.3f} (sd {cv.std():.3f})"
                  f" | LOSO {lo.mean():.3f} (sd {lo.std():.3f}) | folds {len(lo)}")


def perm_test(X, y, g, name, pca_k, n_perm, seed=0):
    """Shuffle labels inside each site, so every site keeps its ASD proportion."""
    rng = np.random.RandomState(seed)
    real = loso_scores(X, y, g, name, pca_k)[0].mean()
    perm = []
    for _ in range(n_perm):
        ys = y.copy()
        for s in np.unique(g):
            idx = np.where(g == s)[0]
            ys[idx] = rng.permutation(y[idx])
        perm.append(loso_scores(X, ys, g, name, pca_k)[0].mean())
    perm = np.array(perm)
    p = (np.sum(perm >= real) + 1) / (n_perm + 1)
    print(f"{name:7s} | real {real:.3f} | shuffled mean {perm.mean():.3f}"
          f" (max {perm.max():.3f}) | p = {p:.4f}")


# ----------------------------- quantum ----------------------------
def get_quantum_fitter():
    try:
        import pennylane as qml
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pennylane"], check=True)
        import pennylane as qml
    from pennylane import numpy as pnp

    n_q, n_l = 4, 3
    dev = qml.device("default.qubit", wires=n_q)

    @qml.qnode(dev, interface="autograd")
    def circuit(x, w):
        qml.AngleEmbedding(x, wires=range(n_q), rotation="Y")
        qml.StronglyEntanglingLayers(w, wires=range(n_q))
        return qml.expval(qml.PauliZ(0))

    def fit_predict(Xtr, ytr, Xte, seed, steps=30, max_train=100):
        rs = np.random.RandomState(seed)
        mn, mx = Xtr.min(axis=0), Xtr.max(axis=0)
        sc = lambda A: np.clip((A - mn) / (mx - mn + 1e-9), 0, 1) * np.pi
        Xa, Xb = sc(Xtr), sc(Xte)
        if len(Xa) > max_train:
            idx = rs.choice(len(Xa), max_train, replace=False)
            Xa, ytr = Xa[idx], ytr[idx]
        ya = pnp.array(2 * ytr - 1, requires_grad=False)
        w = pnp.array(rs.uniform(0, 2 * np.pi, (n_l, n_q, 3)), requires_grad=True)
        opt = qml.AdamOptimizer(stepsize=0.1)

        def cost(w):
            return pnp.mean((pnp.stack([circuit(x, w) for x in Xa]) - ya) ** 2)

        for _ in range(steps):
            w = opt.step(cost, w)
        return np.array([float(circuit(x, w)) for x in Xb])

    return fit_predict


def reduce_pca(Xtr, Xte, k=4):
    sc = StandardScaler().fit(Xtr)
    pca = PCA(n_components=k).fit(sc.transform(Xtr))
    return pca.transform(sc.transform(Xtr)), pca.transform(sc.transform(Xte))


def quantum_eval(X, y, g, n_seeds, tag, do_cv=False):
    fit_predict = get_quantum_fitter()
    folds = []
    for tr, te in LeaveOneGroupOut().split(X, y, g):
        if len(np.unique(y[te])) < 2:
            continue
        A, B = reduce_pca(X[tr], X[te])
        folds.append((tr, te, A, B, g[te][0]))

    print(f"\n===== Quantum (4 qubits, 3 layers, 30 steps), {n_seeds} seeds, {tag} =====")
    seed_means, per_site = [], {}
    for seed in range(n_seeds):
        a = []
        for tr, te, A, B, s in folds:
            v = roc_auc_score(y[te], fit_predict(A, y[tr], B, seed))
            a.append(v)
            per_site.setdefault(s, []).append(v)
        seed_means.append(np.mean(a))
        print(f"seed {seed}: LOSO mean AUC {np.mean(a):.3f}")
    print(f"Quantum over {n_seeds} seeds: mean {np.mean(seed_means):.3f} | "
          f"sd {np.std(seed_means):.3f} | min {np.min(seed_means):.3f} | max {np.max(seed_means):.3f}")
    if len(per_site) <= 5:
        for s in sorted(per_site):
            print(f"  site {s}: mean {np.mean(per_site[s]):.3f} (sd {np.std(per_site[s]):.3f})")

    if do_cv:
        out = []
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
            A, B = reduce_pca(X[tr], X[te])
            out.append(roc_auc_score(y[te], fit_predict(A, y[tr], B, 0)))
        print(f"Quantum 5-fold (seed 0): {np.mean(out):.3f} (sd {np.std(out):.3f})")


# ============================ PART A: DTI ============================
def run_dti():
    print("\n" + "=" * 72 + "\nPART A: ABIDE II DTI\n" + "=" * 72)
    files = sorted(glob.glob("*.csv"))
    print("CSV files in this folder:", files)

    def pick(keywords, must_not=()):
        for f in files:
            n = f.lower()
            if all(k in n for k in keywords) and not any(m in n for m in must_not):
                return f
        return None

    asd_file = pick(["asd", "site"], must_not=["control", "tdc", "hc"])
    ctl_file = pick(["control", "site"]) or pick(["tdc", "site"]) or pick(["hc", "site"])
    print("ASD file:", asd_file, "| Control file:", ctl_file)
    if asd_file is None or ctl_file is None:
        print("DTI files not found, skipping Part A. Upload the two 'with site code' CSVs.")
        return

    asd = pd.read_csv(asd_file)
    ctl = pd.read_csv(ctl_file)
    for d in (asd, ctl):
        d.columns = [c.strip() for c in d.columns]
    asd["label"] = 1
    ctl["label"] = 0
    df = pd.concat([asd, ctl], ignore_index=True)

    site_col = [c for c in df.columns if "site" in c.lower()][0]
    feat_cols = [c for c in df.columns if c not in ("image_id", site_col, "label")
                 and pd.api.types.is_numeric_dtype(df[c])]
    df = df.dropna(subset=feat_cols, how="any").reset_index(drop=True)

    X_all = df[feat_cols].values.astype(float)
    y_all = df["label"].values
    g_all = df[site_col].values
    print(f"Subjects: {len(df)} | ASD: {int(y_all.sum())} | Control: {int((1 - y_all).sum())}"
          f" | Features: {len(feat_cols)} | Sites: {len(np.unique(g_all))}"
          f"   (earlier runs: 150 / 87 / 63 / 100 / 4)")
    print(df.groupby(site_col)["label"].agg(["count", "sum"]).rename(columns={"sum": "ASD"}))
    zero_rows = int((df[feat_cols].abs().sum(axis=1) == 0).sum())
    print("Rows whose features are all zero (kept, to match earlier runs):", zero_rows)

    # A1. Classical models on 4 PCA components, raw vs per-site z-score
    classical_table(X_all, y_all, g_all, "DTI, all sites", 4)
    keep = g_all != 4                      # site 4 has ASD only, no controls
    X0, y, g = X_all[keep], y_all[keep], g_all[keep]
    classical_table(X0, y, g, "DTI, site 4 removed", 4)

    # A2. Per-site AUC after z-scoring (sites 1-3)
    Xz = per_site_zscore(X0, g)
    print("\n===== DTI sites 1-3, per-site z-score: AUC at each held-out site =====")
    for name in MODELS:
        lo, sites = loso_scores(Xz, y, g, name, 4)
        print(f"{name:7s}", {int(s): round(float(v), 3) for s, v in zip(sites, lo)})

    # A3. Shuffled-label test
    print(f"\n===== DTI sites 1-3, per-site z-score, {N_PERM} permutations, LOSO AUC =====")
    for name in MODELS:
        perm_test(Xz, y, g, name, 4, N_PERM)

    # A4. Quantum
    if RUN_QUANTUM_DTI:
        quantum_eval(Xz, y, g, N_SEEDS_DTI, "DTI sites 1-3, per-site z-score", do_cv=True)


# ====================== PART B: ABIDE I corpus callosum ======================
def run_abide1():
    print("\n" + "=" * 72 + "\nPART B: ABIDE I corpus callosum\n" + "=" * 72)
    for z in glob.glob("*.zip"):
        zipfile.ZipFile(z).extractall("abide_cc")
    hits = glob.glob("abide_cc/**/Phenotypic_V1_0b.csv", recursive=True)
    if not hits:
        print("ABIDE I files not found, skipping Part B. Upload the Pardoe zip.")
        return
    folder = os.path.dirname(hits[0])

    pheno = pd.read_csv(os.path.join(folder, "Phenotypic_V1_0b.csv"))
    cc = pd.read_csv(os.path.join(folder, "abide.cc.area.csv"))
    rating = pd.read_csv(os.path.join(folder, "abide_scan_rating.csv"))
    for d in (pheno, cc, rating):
        d.columns = [c.strip() for c in d.columns]

    def subject_number(series):
        return pd.to_numeric(series.astype(str).str.extract(r"(\d{5,7})")[0], errors="coerce")

    cc["SUB_ID"] = subject_number(cc["ID"])
    rating["SUB_ID"] = subject_number(rating["sub.id"])
    pheno["SUB_ID"] = pd.to_numeric(pheno["SUB_ID"], errors="coerce")

    feat_cols = ["CC_area", "CC_perimeter", "CC_circularity", "CC_length",
                 "W1", "W2", "W3", "W4", "W5", "W6", "W7"]
    cc = cc.dropna(subset=["SUB_ID"]).drop_duplicates("SUB_ID")
    rating = rating.dropna(subset=["SUB_ID"]).drop_duplicates("SUB_ID")
    pheno = pheno.dropna(subset=["SUB_ID"]).drop_duplicates("SUB_ID")
    for d in (cc, rating, pheno):
        d["SUB_ID"] = d["SUB_ID"].astype(int)
    rating["scan.quality"] = pd.to_numeric(rating["scan.quality"], errors="coerce")

    df = (pheno[["SUB_ID", "DX_GROUP", "SITE_ID"]]
          .merge(cc[["SUB_ID"] + feat_cols], on="SUB_ID")
          .merge(rating[["SUB_ID", "scan.quality"]], on="SUB_ID"))
    df = df[df["scan.quality"] >= 3].dropna(subset=feat_cols).reset_index(drop=True)
    df["label"] = (df["DX_GROUP"] == 1).astype(int)   # 1 = ASD, 2 = control

    X0 = df[feat_cols].values.astype(float)
    y = df["label"].values
    g = df["SITE_ID"].values
    print(f"Subjects: {len(df)} | ASD: {int(y.sum())} | Control: {int((1 - y).sum())}"
          f" | Sites: {len(np.unique(g))} | Features: {len(feat_cols)}"
          f"   (expected 1035 / 484 / 551 / 20 / 11)")

    # B1. Classical models on all 11 features (no PCA), raw vs per-site z-score
    classical_table(X0, y, g, "ABIDE I corpus callosum", None)

    # B2. Shuffled-label test on per-site z-score
    Xz = per_site_zscore(X0, g)
    names = MODELS if PERM_RF_ABIDE1 else ["LogReg", "SVM"]
    print(f"\n===== ABIDE I, per-site z-score, {N_PERM} permutations, LOSO AUC =====")
    for name in names:
        perm_test(Xz, y, g, name, None, N_PERM)

    # B3. Quantum (optional)
    if RUN_QUANTUM_ABIDE1:
        quantum_eval(Xz, y, g, N_SEEDS_ABIDE1, "ABIDE I, per-site z-score")


# ================================ MAIN ================================
if RUN_DTI:
    run_dti()
if RUN_ABIDE1:
    run_abide1()
print(f"\nFinished in {(time.time() - T0) / 60:.1f} minutes")




OUTPUT

========================================================================
PART A: ABIDE II DTI
========================================================================
CSV files in this folder: ['caracteristics_ASD_combat.csv', 'caracteristics_ASD_with_sites_coded.csv', 'caracteristics_ASD_zscores.csv', 'caracteristics_CONTROLS_combat.csv', 'caracteristics_CONTROLS_zscores.csv', 'caracteristics_valid_CONTROLs_with_sites_coded.csv']
ASD file: caracteristics_ASD_with_sites_coded.csv | Control file: caracteristics_valid_CONTROLs_with_sites_coded.csv
Subjects: 150 | ASD: 87 | Control: 63 | Features: 100 | Sites: 4   (earlier runs: 150 / 87 / 63 / 100 / 4)
              count  ASD
Site_id_code            
1                54   30
2                38   19
3                44   24
4                14   14
Rows whose features are all zero (kept, to match earlier runs): 0

===== DTI, all sites: subjects 150, ASD 87, control 63, sites 4 =====
raw               LogReg  | 5-fold 0.617 (sd 0.087) | LOSO 0.631 (sd 0.048) | folds 3
raw               SVM     | 5-fold 0.567 (sd 0.105) | LOSO 0.564 (sd 0.130) | folds 3
raw               RF      | 5-fold 0.560 (sd 0.038) | LOSO 0.596 (sd 0.065) | folds 3
per-site z-score  LogReg  | 5-fold 0.622 (sd 0.099) | LOSO 0.620 (sd 0.032) | folds 3
per-site z-score  SVM     | 5-fold 0.697 (sd 0.042) | LOSO 0.745 (sd 0.031) | folds 3
per-site z-score  RF      | 5-fold 0.688 (sd 0.028) | LOSO 0.714 (sd 0.052) | folds 3

===== DTI, site 4 removed: subjects 136, ASD 73, control 63, sites 3 =====
raw               LogReg  | 5-fold 0.569 (sd 0.083) | LOSO 0.605 (sd 0.046) | folds 3
raw               SVM     | 5-fold 0.526 (sd 0.099) | LOSO 0.472 (sd 0.091) | folds 3
raw               RF      | 5-fold 0.533 (sd 0.055) | LOSO 0.554 (sd 0.027) | folds 3
per-site z-score  LogReg  | 5-fold 0.618 (sd 0.105) | LOSO 0.612 (sd 0.035) | folds 3
per-site z-score  SVM     | 5-fold 0.680 (sd 0.073) | LOSO 0.714 (sd 0.015) | folds 3
per-site z-score  RF      | 5-fold 0.647 (sd 0.101) | LOSO 0.700 (sd 0.023) | folds 3

===== DTI sites 1-3, per-site z-score: AUC at each held-out site =====
LogReg  {1: 0.657, 2: 0.571, 3: 0.608}
SVM     {1: 0.693, 2: 0.723, 3: 0.725}
RF      {1: 0.688, 2: 0.733, 3: 0.681}

===== DTI sites 1-3, per-site z-score, 500 permutations, LOSO AUC =====
LogReg  | real 0.612 | shuffled mean 0.497 (max 0.681) | p = 0.0299
SVM     | real 0.714 | shuffled mean 0.500 (max 0.678) | p = 0.0020
RF      | real 0.700 | shuffled mean 0.498 (max 0.652) | p = 0.0020

===== Quantum (4 qubits, 3 layers, 30 steps), 10 seeds, DTI sites 1-3, per-site z-score =====
seed 0: LOSO mean AUC 0.627
seed 1: LOSO mean AUC 0.647
seed 2: LOSO mean AUC 0.666
seed 3: LOSO mean AUC 0.648
seed 4: LOSO mean AUC 0.583
seed 5: LOSO mean AUC 0.652
seed 6: LOSO mean AUC 0.640
seed 7: LOSO mean AUC 0.638
seed 8: LOSO mean AUC 0.650
seed 9: LOSO mean AUC 0.646
Quantum over 10 seeds: mean 0.640 | sd 0.021 | min 0.583 | max 0.666
  site 1: mean 0.686 (sd 0.015)
  site 2: mean 0.614 (sd 0.060)
  site 3: mean 0.619 (sd 0.014)
Quantum 5-fold (seed 0): 0.592 (sd 0.091)

========================================================================
PART B: ABIDE I corpus callosum
========================================================================
Subjects: 1035 | ASD: 484 | Control: 551 | Sites: 20 | Features: 11   (expected 1035 / 484 / 551 / 20 / 11)

===== ABIDE I corpus callosum: subjects 1035, ASD 484, control 551, sites 20 =====
raw               LogReg  | 5-fold 0.537 (sd 0.025) | LOSO 0.551 (sd 0.084) | folds 20
raw               SVM     | 5-fold 0.544 (sd 0.057) | LOSO 0.535 (sd 0.075) | folds 20
raw               RF      | 5-fold 0.526 (sd 0.068) | LOSO 0.533 (sd 0.080) | folds 20
per-site z-score  LogReg  | 5-fold 0.530 (sd 0.010) | LOSO 0.536 (sd 0.083) | folds 20
per-site z-score  SVM     | 5-fold 0.549 (sd 0.045) | LOSO 0.543 (sd 0.077) | folds 20
per-site z-score  RF      | 5-fold 0.527 (sd 0.034) | LOSO 0.536 (sd 0.069) | folds 20

===== ABIDE I, per-site z-score, 500 permutations, LOSO AUC =====
LogReg  | real 0.536 | shuffled mean 0.500 (max 0.593) | p = 0.0958
SVM     | real 0.543 | shuffled mean 0.500 (max 0.576) | p = 0.0599

Finished in 118.1 minutes



