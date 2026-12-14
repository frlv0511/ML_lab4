"""Лабораторная работа №4. Классификация изображений CIFAR-100: классические методы, ансамбли, CNN (PyTorch).
Вариант 18. Запуск: python lab4.py  (QUICK=1 python lab4.py - быстрая проверка на малой выборке)."""
import os, sys, time, json, pickle, tarfile, copy, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch, torch.nn as nn
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, PredefinedSplit
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, BaggingClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score
from xgboost import XGBClassifier
warnings.filterwarnings("ignore")

VARIANT = 18
BIN_SUPER = "trees"                                     # 1) бинарная: суперкласс trees против остальных
MULTI = ["maple_tree", "palm_tree", "pine_tree"]        # 2,3) многоклассовая: maple, palm, pine
MLAB = ["rocket", "pickup_truck", "orange"]             # 4) многометочная: комбинации суперкласс+класс
SEED, QUICK = 42, bool(os.environ.get("QUICK"))
EP1, EP, BS1, BS = (2, 3, 128, 64) if QUICK else (12, 40, 128, 64)
R = "results"; os.makedirs(R, exist_ok=True)
torch.set_num_threads(2); np.random.seed(SEED)
T0 = time.time()
def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)

# ---------------------------------------------------------------- данные
D = "data/cifar-100-python"
if not os.path.isdir(D):
    tar = os.environ.get("CIFAR_TAR", "cifar-100-python.tar.gz")
    with tarfile.open(tar) as t: t.extractall("data", filter="data")
ld = lambda f: pickle.load(open(f"{D}/{f}", "rb"), encoding="latin1")   # официальный архив cifar-100-python (md5 eb9058c3a382ffc7106e4002c42a8d85)
tr, te, meta = ld("train"), ld("test"), ld("meta")
FN, CN = meta["fine_label_names"], meta["coarse_label_names"]
img = lambda d: d["data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
Xa, Xt = img(tr), img(te)
fa, ft = np.array(tr["fine_labels"]), np.array(te["fine_labels"])
ca, ct = np.array(tr["coarse_labels"]), np.array(te["coarse_labels"])
log("CIFAR-100:", Xa.shape, Xt.shape)

# ---------------------------------------------------------------- задачи
tasks = {}
def mk(name, Xtr, Xte, ytr, yte, strat, cls, cmlabels, val_n):
    """ytr/yte - формы для классических моделей; decoded - метки для метрик; strat - для стратификации"""
    tasks[name] = dict(Xtr=Xtr, Xte=Xte, ytr=ytr, yte=yte, strat=strat, cls=cls, cml=cmlabels, val_n=val_n)
# T1: бинарная на всём наборе, отдельная валидационная выборка 5000
pos = CN.index(BIN_SUPER)
nv = 1000 if QUICK else 5000
if QUICK:
    s = np.random.RandomState(0); ia, it = s.permutation(len(Xa))[:6000], s.permutation(len(Xt))[:2000]
    Xa, fa, ca, Xt, ft, ct = Xa[ia], fa[ia], ca[ia], Xt[it], ft[it], ct[it]
mk("T1", Xa, Xt, (ca == pos).astype(int), (ct == pos).astype(int), fa, ["не trees", "trees"], None, nv)
# T2/T3/T4: изображения трёх классов
full_a = np.array(tr["fine_labels"]); full_t = np.array(te["fine_labels"])
Xa_f, Xt_f = img(tr), img(te); ca_f, ct_f = np.array(tr["coarse_labels"]), np.array(te["coarse_labels"])
def sub(names):
    idx = [FN.index(n) for n in names]
    ma, mt = np.isin(full_a, idx), np.isin(full_t, idx)
    la = np.array([idx.index(v) for v in full_a[ma]]); lt = np.array([idx.index(v) for v in full_t[mt]])
    return idx, Xa_f[ma], Xt_f[mt], la, lt, ca_f[ma], ct_f[mt]
idx, Xs, Xst, ls, lst, cs, cst = sub(MULTI)
mk("T2", Xs, Xst, ls, lst, ls, [n.split("_")[0] for n in MULTI], None, 225)
oh = lambda l, k: np.eye(k, dtype=int)[l]
mk("T3", Xs, Xst, oh(ls, 3), oh(lst, 3), ls, [n.split("_")[0] for n in MULTI], None, 225)
idx, Xm, Xmt, lm, lmt, cm, cmt = sub(MLAB)
sup_idx = sorted(set(cm.tolist()))                      # суперклассы трёх классов: vehicles_2, vehicles_1, fruit_and_vegetables
sup_of = [int(cm[np.where(lm == k)[0][0]]) for k in range(3)]
assert len(set(sup_of)) == 3
ml = lambda l: np.hstack([oh(l, 3), oh(l, 3)])   # [3 точных класса | 3 суперкласса]; суперкласс k-го класса - k-й (все три различны)
mk("T4", Xm, Xmt, ml(lm), ml(lmt), lm, ["rocket+veh2", "pickup+veh1", "orange+fruit"], None, 225)   # комбинации «класс+суперкласс»
NAMES = {"T1": f"1. Бинарная ({BIN_SUPER} / остальные)", "T2": "2. Многоклассовая (категориальные метки)",
         "T3": "3. Многоклассовая (one-hot)", "T4": "4. Многометочная (суперкласс+класс)"}
for k, t in tasks.items():
    log(k, "train", t["Xtr"].shape, "test", t["Xte"].shape, "y", t["ytr"].shape,
        "доля позитивов" if k == "T1" else "", round(float(t["ytr"].mean()), 4) if k == "T1" else "")

def dec(task, y):
    """метки -> форма для метрик: T1,T2 вектор, T3 индекс класса, T4 матрица (n,6)"""
    return y.argmax(1) if task == "T3" else y

# ---------------------------------------------------------------- метрики
def metrics(task, yd, p):
    r = dict(acc=accuracy_score(yd, p))
    n = len(yd); r["ci95"] = 1.96 * np.sqrt(r["acc"] * (1 - r["acc"]) / n)
    if task == "T1":
        r.update(bal_acc=balanced_accuracy_score(yd, p), precision=precision_score(yd, p, zero_division=0),
                 recall=recall_score(yd, p), f1=f1_score(yd, p))
    if task == "T4": r["hamming_acc"] = float((yd == p).mean())
    return r

# ---------------------------------------------------------------- классические методы и ансамбли
def scores(m, Z):
    if hasattr(m, "predict_proba"):
        p = m.predict_proba(Z)
        return np.stack([q[:, 1] for q in p], 1) if isinstance(p, list) else p
    return m.decision_function(Z)
def predict(task, m, Z): return scores(m, Z).argmax(1) if task == "T3" else m.predict(Z)

def spec(name, task, gs, spw):
    multi, cw = task in ("T3", "T4"), ("balanced" if task == "T1" else None)
    P = "estimator__" if multi else ""
    q = (lambda g: {k: v[:2] for k, v in g.items()}) if QUICK else (lambda g: g)
    if name == "KNN":
        return KNeighborsClassifier(), q(dict(n_neighbors=[1, 3, 5, 9, 15, 25], weights=["uniform", "distance"])), 2
    if name == "DT":
        return DecisionTreeClassifier(class_weight=cw, random_state=SEED), q(dict(max_depth=[3, 5, 8, 12, None], min_samples_leaf=[1, 5, 20])), 2
    if name == "RF":
        return RandomForestClassifier(class_weight=cw, n_jobs=2, random_state=SEED), q(dict(n_estimators=[100, 300], max_depth=[10, None], min_samples_leaf=[1, 3])), 1
    g = lambda d: {P + k: v for k, v in q(d).items()}
    w = (lambda e: OneVsRestClassifier(e)) if multi else (lambda e: e)
    if name == "SVM":
        Cs = [1, 10] if task == "T1" else [1, 3, 10, 30]
        return w(SVC(kernel="rbf", class_weight=cw, cache_size=1000)), g(dict(C=Cs, gamma=[gs * 0.3, gs, gs * 3])), 2
    if name == "Bagging":
        n = [30, 60] if task == "T1" else [30, 100]
        return w(BaggingClassifier(DecisionTreeClassifier(class_weight=cw), n_jobs=2, random_state=SEED)), g(dict(n_estimators=n, max_samples=[0.3, 0.6])), 1
    if name == "GradBoost":
        return w(XGBClassifier(n_jobs=2, tree_method="hist", random_state=SEED, verbosity=0, scale_pos_weight=spw)), \
            g(dict(n_estimators=[100, 300], max_depth=[3, 6], learning_rate=[0.05, 0.15])), 1
GROUP = {"KNN": "одиночные", "SVM": "одиночные", "DT": "одиночные", "RF": "ансамбли", "Bagging": "ансамбли", "GradBoost": "ансамбли"}
CLS = list(GROUP)

rows, preds, hp, fits = [], {}, {}, {}
def run_classic(task):
    t = tasks[task]; Xtr, Xte = t["Xtr"], t["Xte"]; n = len(Xtr)
    if task == "T1":
        itr, iva = train_test_split(np.arange(n), test_size=t["val_n"], stratify=t["strat"], random_state=SEED)
    else: itr = np.arange(n)
    flat = lambda X: X.reshape(len(X), -1)
    sc = StandardScaler().fit(flat(Xtr[itr])); pca = PCA(100, random_state=SEED).fit(sc.transform(flat(Xtr[itr])))
    f = lambda X: pca.transform(sc.transform(flat(X)))
    Ztr, Zte = f(Xtr[itr]), f(Xte); ytr = t["ytr"][itr]; yte = t["yte"]
    gs = 1.0 / (Ztr.shape[1] * Ztr.var())
    log(f"{task}: PCA 100 комп., доля дисперсии {pca.explained_variance_ratio_.sum():.3f}, gamma_scale={gs:.2e}")
    spw = float((ytr == 0).sum() / (ytr == 1).sum()) if task == "T1" else 1.0
    if task == "T1":
        sub_i = np.random.RandomState(SEED).choice(len(itr), min(10000, len(itr) - t["val_n"]), replace=False)
        Zv = f(Xtr[iva]); yv = t["ytr"][iva]
        Zg, yg = np.vstack([Ztr[sub_i], Zv]), np.concatenate([ytr[sub_i], yv])
        cv = PredefinedSplit([-1] * len(sub_i) + [0] * len(Zv)); sc_name = "balanced_accuracy"
    else:
        Zg, yg = Ztr, ytr
        cv = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(Ztr, t["strat"]))
        sc_name = (lambda m, Z, y: accuracy_score(y.argmax(1), scores(m, Z).argmax(1))) if task == "T3" else "accuracy"
    yd = dec(task, yte)
    for name in CLS:
        est, grid, gj = spec(name, task, gs, spw); t1 = time.time()
        g = GridSearchCV(est, grid, scoring=sc_name, cv=cv, n_jobs=gj, refit=False).fit(Zg, yg)
        best = g.best_params_; est.set_params(**best).fit(Ztr, ytr); dt = time.time() - t1
        p = predict(task, est, Zte); m = metrics(task, yd, p)
        bp = {k.replace("estimator__", ""): (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in best.items()}
        rows.append(dict(task=task, method=name, group=GROUP[name], **m, val_score=g.best_score_, time_s=dt))
        preds[f"{task}|{name}"] = p; hp[f"{task}|{name}"] = bp
        log(f"{task} {name:9s} acc={m['acc']:.4f} " + (f"bal={m['bal_acc']:.4f} " if task == "T1" else "") + f"cv={g.best_score_:.4f} {dt:.0f}s {bp}")

# ---------------------------------------------------------------- свёрточные сети (PyTorch)
def cnn(kind, nout):
    if kind == "CNN-1":      # одиночный свёрточный слой
        return nn.Sequential(nn.Conv2d(3, 16, 3), nn.ReLU(), nn.Flatten(), nn.Linear(16 * 30 * 30, nout))
    if kind == "CNN-2":      # несколько свёрточных слоёв без подвыборки
        return nn.Sequential(nn.Conv2d(3, 16, 3), nn.ReLU(), nn.Conv2d(16, 32, 3), nn.ReLU(), nn.Flatten(), nn.Linear(32 * 28 * 28, nout))
    blk = lambda i, o: [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)]
    return nn.Sequential(*blk(3, 16), *blk(16, 32), *blk(32, 64), nn.Flatten(), nn.Dropout(0.3),   # CNN-3: свёртка+BN+подвыборка
                         nn.Linear(64 * 16, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, nout))
NN = ["CNN-1", "CNN-2", "CNN-3"]
nout = {"T1": 1, "T2": 3, "T3": 3, "T4": 6}
def nn_dec(task, o):
    if task == "T1": return (o[:, 0] > 0).long()
    if task == "T4": return (o > 0).long()
    return o.argmax(1)
def nn_ok(task, o, yd):    # число верных ответов (для T4 - полное совпадение 6 меток)
    p = nn_dec(task, o); return (p == yd).all(1).sum().item() if task == "T4" else (p == yd).sum().item()

curves, params = {}, {}
def run_cnn(task):
    t = tasks[task]; Xtr, Xte = t["Xtr"], t["Xte"]; n = len(Xtr)
    itr, iva = train_test_split(np.arange(n), test_size=t["val_n"], stratify=t["strat"], random_state=SEED)
    mean, std = Xtr[itr].mean((0, 2, 3), keepdims=True), Xtr[itr].std((0, 2, 3), keepdims=True)
    T = lambda X: torch.from_numpy((X - mean) / std)
    xtr, xva, xte = T(Xtr[itr]), T(Xtr[iva]), T(Xte)
    ytr_d, yva_d, yte_d = [torch.from_numpy(dec(task, y)).long() for y in (t["ytr"][itr], t["ytr"][iva], t["yte"])]
    tgt = lambda y: torch.from_numpy(y.astype(np.float32)).reshape(-1, 1) if task == "T1" else \
        (torch.from_numpy(y).long() if task == "T2" else torch.from_numpy(y.astype(np.float32)))
    ytr, yva, yte = tgt(t["ytr"][itr]), tgt(t["ytr"][iva]), tgt(t["yte"])
    if task == "T1": crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float((ytr == 0).sum() / (ytr == 1).sum())))
    elif task == "T2" or task == "T3": crit = nn.CrossEntropyLoss()      # T3: цель - one-hot вектор (вероятности)
    else: crit = nn.BCEWithLogitsLoss()
    ep, bs = (EP1, BS1) if task == "T1" else (EP, BS)
    def evaluate(model, x, y, yd):
        model.eval(); L = 0.0; outs = []
        with torch.no_grad():
            for i in range(0, len(x), 1000):
                o = model(x[i:i + 1000]); L += crit(o, y[i:i + 1000]).item() * len(o); outs.append(o)
        o = torch.cat(outs); return L / len(x), o
    for kind in NN:
        torch.manual_seed(SEED); model = cnn(kind, nout[task]); opt = torch.optim.Adam(model.parameters(), 1e-3)
        params[(task, kind)] = sum(p.numel() for p in model.parameters())
        h = dict(loss=[], acc=[], val_loss=[], val_acc=[]); best = (-1, None, 0); t1 = time.time()
        for e in range(1, ep + 1):
            model.train(); perm = torch.randperm(len(xtr)); L = 0.0; ok = 0
            for i in range(0, len(xtr), bs):
                b = perm[i:i + bs]; opt.zero_grad(); o = model(xtr[b]); l = crit(o, ytr[b]); l.backward(); opt.step()
                L += l.item() * len(b); ok += nn_ok(task, o.detach(), ytr_d[b])
            vl, vo = evaluate(model, xva, yva, yva_d); vp = nn_dec(task, vo)
            vacc = (vp == yva_d).all(1).float().mean().item() if task == "T4" else (vp == yva_d).float().mean().item()
            sel = balanced_accuracy_score(yva_d.numpy(), vp.numpy()) if task == "T1" else vacc
            h["loss"].append(L / len(xtr)); h["acc"].append(ok / len(xtr)); h["val_loss"].append(vl); h["val_acc"].append(vacc)
            if sel > best[0]: best = (sel, copy.deepcopy(model.state_dict()), e)
        model.load_state_dict(best[1]); dt = time.time() - t1
        _, to = evaluate(model, xte, yte, yte_d); p = nn_dec(task, to).numpy(); m = metrics(task, dec(task, t["yte"]), p)
        h["best_epoch"] = best[2]; curves[(task, kind)] = h; preds[f"{task}|{kind}"] = p
        rows.append(dict(task=task, method=kind, group="свёрточные сети", **m, val_score=best[0], time_s=dt, params=params[(task, kind)], best_epoch=best[2]))
        log(f"{task} {kind} параметров={params[(task, kind)]} лучшая эпоха={best[2]}/{ep} acc={m['acc']:.4f} " + (f"bal={m['bal_acc']:.4f} " if task == "T1" else "") + f"{dt:.0f}s")

# ---------------------------------------------------------------- запуск
for tk in tasks:
    run_classic(tk); run_cnn(tk)
    pd.DataFrame(rows).to_csv(f"{R}/results_table.csv", index=False)
res = pd.DataFrame(rows)
json.dump(hp, open(f"{R}/best_hyperparams.json", "w"), ensure_ascii=False, indent=1)
np.savez(f"{R}/predictions.npz", **{k: v for k, v in preds.items()})
pd.DataFrame([dict(task=k[0], model=k[1], epoch=i + 1, **{m: h[m][i] for m in ("loss", "acc", "val_loss", "val_acc")})
              for k, h in curves.items() for i in range(len(h["loss"]))]).to_csv(f"{R}/cnn_history.csv", index=False)
pd.DataFrame([dict(task=k[0], model=k[1], params=v) for k, v in params.items()]).to_csv(f"{R}/cnn_params.csv", index=False)
ALL = CLS + NN

# ---------------------------------------------------------------- графики
plt.rcParams.update({"font.size": 9})
def cmatrix(task, p):
    t = tasks[task]; yt = dec(task, t["yte"]); k = len(t["cls"])
    if task == "T4":     # строки - истинная комбинация, столбцы - предсказанные комбинации + «другая»
        pat = np.array([ml(np.array([j]))[0] for j in range(3)])
        tr_i = t["yte"][:, :3].argmax(1); pr = np.full(len(p), 3)
        for j in range(3): pr[(p == pat[j]).all(1)] = j
        C = np.zeros((3, 4), int); np.add.at(C, (tr_i, pr), 1); return C, t["cls"], t["cls"] + ["другая"]
    C = np.zeros((k, k), int); np.add.at(C, (yt, p), 1); return C, t["cls"], t["cls"]
for tk in tasks:
    fig, ax = plt.subplots(3, 3, figsize=(12, 11))
    for a, name in zip(ax.ravel(), ALL):
        C, rl, cl = cmatrix(tk, preds[f"{tk}|{name}"]); a.imshow(C, cmap="Blues", vmin=0)
        for i in range(C.shape[0]):
            for j in range(C.shape[1]): a.text(j, i, C[i, j], ha="center", va="center", color="white" if C[i, j] > C.max() / 2 else "#1f3a6e")
        a.set_xticks(range(len(cl))); a.set_xticklabels(cl, rotation=25 if tk == "T4" else 0, ha="left" if tk == "T4" else "center", fontsize=8)
        a.set_yticks(range(len(rl))); a.set_yticklabels(rl, fontsize=8)
        a.xaxis.tick_top(); a.set_xlabel("Предсказание", labelpad=10); a.xaxis.set_label_position("top"); a.set_ylabel("Истинный класс")
        r = res[(res.task == tk) & (res.method == name)].iloc[0]
        a.set_title(f"{name}  (Accuracy {r.acc:.3f})", y=-0.1, fontsize=10)
    fig.suptitle(f"Матрицы ошибок на тестовой выборке: {NAMES[tk]}", y=0.995); fig.tight_layout(); fig.savefig(f"{R}/fig_cm_{tk}.png", dpi=110); plt.close(fig)
    fig, ax = plt.subplots(2, 3, figsize=(12, 6.5), sharex=True)
    for j, kind in enumerate(NN):
        h = curves[(tk, kind)]; e = range(1, len(h["loss"]) + 1)
        for r_, (a_, b_, ttl) in enumerate((("loss", "val_loss", "Функция потерь"), ("acc", "val_acc", "Accuracy"))):
            ax[r_, j].plot(e, h[a_], label="обучение"); ax[r_, j].plot(e, h[b_], label="валидация")
            ax[r_, j].axvline(h["best_epoch"], color="gray", ls=":", lw=1); ax[r_, j].set_title(f"{kind}: {ttl}"); ax[r_, j].grid(alpha=.3)
            if r_ == 1: ax[r_, j].set_xlabel("Эпоха")
    ax[0, 0].legend(); [x.xaxis.set_major_locator(plt.MaxNLocator(integer=True)) for x in ax.ravel()]; fig.suptitle(f"Кривые обучения: {NAMES[tk]}"); fig.tight_layout(); fig.savefig(f"{R}/fig_curves_{tk}.png", dpi=110); plt.close(fig)
fig, ax = plt.subplots(2, 2, figsize=(12, 7))
col = {"одиночные": "#4c78a8", "ансамбли": "#f58518", "свёрточные сети": "#54a24b"}
for a, tk in zip(ax.ravel(), tasks):
    r = res[res.task == tk].set_index("method").loc[ALL]; a.bar(ALL, r.acc, color=[col[g] for g in r.group], yerr=r.ci95, capsize=2)
    for i, (v, c_) in enumerate(zip(r.acc, r.ci95)): a.text(i, v + c_ + 0.008, f"{v:.3f}", ha="center", fontsize=8)
    a.set_ylim(0, 1.08); a.set_title(NAMES[tk] + ("\nпунктир - доля класса «не trees» (ответ «всегда 0»)" if tk == "T1" else "\nпунктир - случайное угадывание (1/3)"), fontsize=9); a.tick_params(axis="x", rotation=30); a.grid(axis="y", alpha=.3)
    if tk == "T1": a.axhline(1 - tasks[tk]["yte"].mean(), color="gray", ls="--", lw=1)
    else: a.axhline(1 / 3, color="gray", ls="--", lw=1)
fig.suptitle("Accuracy на тестовой выборке (вертикальные отрезки - 95 % доверительный интервал)"); fig.tight_layout(); fig.savefig(f"{R}/fig_accuracy.png", dpi=120); plt.close(fig)
fig, ax = plt.subplots(figsize=(9, 3.8)); r = res[res.task == "T1"].set_index("method").loc[ALL]; xx = np.arange(len(ALL)); wd = 0.27
for j, (c_, lb) in enumerate((("acc", "Accuracy"), ("bal_acc", "Balanced accuracy"), ("f1", "F1 (класс trees)"))): ax.bar(xx + (j - 1) * wd, r[c_], wd, label=lb)
ax.set_xticks(xx); ax.set_xticklabels(ALL); ax.legend(fontsize=8, ncol=3, loc="upper center"); ax.set_ylim(0, 1.12); ax.grid(axis="y", alpha=.3)
ax.set_title("Бинарная задача: Accuracy, сбалансированная точность и F1 на тестовой выборке"); fig.tight_layout(); fig.savefig(f"{R}/fig_t1_balanced.png", dpi=120); plt.close(fig)
# примеры изображений
fig, ax = plt.subplots(6, 8, figsize=(10, 8))
for r_, nm in enumerate(MULTI + MLAB):
    ii = np.where(full_a == FN.index(nm))[0][:8]
    for c_, i in enumerate(ii): ax[r_, c_].imshow(np.transpose(Xa_f[i], (1, 2, 0))); ax[r_, c_].axis("off")
    ax[r_, 0].set_title(nm, loc="left", fontsize=9)
fig.tight_layout(); fig.savefig(f"{R}/fig_samples.png", dpi=100); plt.close(fig)

# ---------------------------------------------------------------- итоговые таблицы
piv = res.pivot(index="method", columns="task", values="acc").loc[ALL]
with pd.ExcelWriter("results_Comparison.xlsx") as w:
    res.to_excel(w, sheet_name="Результаты", index=False); piv.to_excel(w, sheet_name="Accuracy")
    pd.DataFrame([dict(task=k[0], model=k[1], params=v) for k, v in params.items()]).to_excel(w, sheet_name="Параметры CNN", index=False)
log("Accuracy по задачам:\n" + piv.round(4).to_string()); log("Готово")
