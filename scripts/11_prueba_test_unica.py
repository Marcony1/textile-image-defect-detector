"""Prueba única en TEST: producción vs ensamble de 7 (elegido solo con validación).

Se corrió una sola vez (27 nov 2026); el resultado queda en reports/experiments/prueba_test/.
Si los CSV ya existen no vuelve a evaluar con GPU, solo recalcula las métricas.
    python scripts/11_prueba_test_unica.py
"""
import sys, json, tempfile, importlib.util
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src")
spec = importlib.util.spec_from_file_location("e9", "scripts/09_experiment_val.py"); e9 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e9)
from galia.models import ClassifierTilePredictor
OUT = Path("reports/experiments/prueba_test"); OUT.mkdir(exist_ok=True)
M="models/tile_cls_efficientnet_b0"; R="models/tile_cls_resnet50"
CFG = {"ens_hn_s7": [M+".pt", M+"_basic_s7.pt"],
       "ens_todos_b0x4_r50x3": [M+".pt", M+"_basic_s7.pt", M+"_basic_s11.pt", M+"_basic_s23.pt", R+"_basic_s7.pt", R+"_basic_s11.pt", R+"_basic_s23.pt"]}
df = e9.load_manifest(); test = df[df.split == "test"]
print("toallas test:", len(test), (test.label=="NG").sum(), "NO OK", flush=True)
D = {}
for name, ws in CFG.items():
    f = OUT / f"{name}_test.csv"
    if not f.exists():
        t = Path(tempfile.mkdtemp())/"e.json"; t.write_text(json.dumps({"members":[str(Path(w).resolve()) for w in ws],"tta":False,"agg":"max"}))
        p = ClassifierTilePredictor(t); rows=[]
        for i, r in enumerate(test.itertuples()):
            img,_ = e9.load_image(r.path, r.source); res = p(img)
            s = np.array([x for _, x in res.tile_scores])
            rows.append(dict(image_id=r.image_id, source=r.source, capture=r.capture, label=r.label, category=r.category, top2=p.aggregate(s, "top2")))
            if (i+1) % 100 == 0: print(name, i+1, flush=True)
        pd.DataFrame(rows).to_csv(f, index=False)
    D[name] = pd.read_csv(f, keep_default_na=False)

def z_with(ref, d):  # calibra con las OK de validación de cada cámara (como en operación)
    z = np.full(len(d), np.nan)
    for cap, g in d.groupby("capture"):
        ok = ref.loc[(ref.capture==cap)&(ref.label=="OK"), "top2"]
        if len(ok)==0: ok = g.loc[g.label=="OK","top2"]
        q1, med, q3 = np.percentile(ok, [25,50,75]); z[d.index.get_indexer(g.index)] = (g.top2-med)/max(q3-q1,1e-6)
    return z
res = {}
for name, d in D.items():
    v = pd.read_csv(f"reports/experiments/{name}_val.csv", keep_default_na=False)
    m = e9.metrics(d, "top2")
    # umbral fijado en validación (cámara de producción, 95 % de detección), aplicado a test
    zv = z_with(v, v); yv = (v.label=="NG").to_numpy(); pv = (v.capture==e9.PROD).to_numpy()
    for r in (0.95,):
        pos = np.sort(zv[pv & yv])[::-1]; thr = pos[int(np.ceil(r*len(pos)))-1]
    zt = z_with(v, d); yt = (d.label=="NG").to_numpy(); pt = (d.capture==e9.PROD).to_numpy()
    m["umbral_val_recall_prod"] = float((zt[pt & yt] >= thr).mean()); m["umbral_val_fa_prod"] = float((zt[pt & ~yt] >= thr).mean())
    m["n_ng_prod"] = int((pt&yt).sum()); m["n_ok_prod"] = int((pt&~yt).sum())
    res[name] = {k: round(float(x),4) for k,x in m.items()}
    print(name, res[name])
dl = e9.paired_delta(D["ens_todos_b0x4_r50x3"], D["ens_hn_s7"], "top2", "top2")
res["delta_7_vs_prod"] = dl; print("delta", dl)
(OUT/"resultado.json").write_text(json.dumps(res, indent=2))
