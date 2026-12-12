"""BO가 고른 조건으로 모델 C를 학습해 테스트셋에서 딱 한 번 평가한다.
시드 42(BO 때와 같은 시드)로 만든 모델을 대표로 쓰고, 시드 1·2로도 학습해 결과가 우연인지 확인한다."""
import os, sys, json, time, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import importlib.util
OUT = sys.argv[1]
spec = importlib.util.spec_from_file_location("bo", os.path.join(os.path.dirname(__file__), "bo_lib.py")); bo = importlib.util.module_from_spec(spec); spec.loader.exec_module(bo)
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow import keras
d = np.load(os.path.join(OUT, "patches.npz")); Xte, yte = d["X_test"], d["y_test"]
trials = json.load(open(os.path.join(OUT, "bayes_trials.json")))
best = max(trials, key=lambda r: r["val_macro_f1"]); p = {k: best[k] for k in ["lr", "drop", "l2", "aug"]}
CLS = ["정상", "균열", "포트홀"]; res = json.load(open(os.path.join(OUT, "results.json"))); seeds = {}
for seed in [42, 1, 2]:
    t = time.time(); m = bo.build(**p, seed=seed); h = bo.fit(m, *bo.data(OUT))
    pr = m.predict(Xte, verbose=0); yp = pr.argmax(1); cm = confusion_matrix(yte, yp, labels=[0, 1, 2])
    rep = classification_report(yte, yp, target_names=CLS, output_dict=True, zero_division=0)
    r = {"cm": cm.tolist(), "acc": rep["accuracy"], "loss": float(keras.losses.sparse_categorical_crossentropy(yte, pr).numpy().mean()),
         "per_class": {k: {"precision": rep[k]["precision"], "recall": rep[k]["recall"], "f1": rep[k]["f1-score"]} for k in CLS},
         "pothole_to_normal": int(cm[2, 0]), "crack_to_normal": int(cm[1, 0]), "n_per_class": int((yte == 0).sum()),
         "history": {k: [float(v) for v in vs] for k, vs in h.history.items()}, "epochs": len(h.history["loss"]),
         "best_epoch": int(np.argmin(h.history["val_loss"])) + 1, "train_sec": round(time.time() - t, 1), "params": int(m.count_params()), "hp": p, "seed": seed}
    seeds[seed] = r; print(seed, round(r["acc"], 3), r["pothole_to_normal"], r["crack_to_normal"], flush=True)
    if seed == 42: np.save(os.path.join(OUT, "prob_C.npy"), pr); m.save(os.path.join(OUT, "model_C.keras"))
res["C"] = seeds[42]; res["C"]["seed_runs"] = {str(s): {"acc": v["acc"], "macro_f1": float(np.mean([v["per_class"][c]["f1"] for c in CLS])),
                                                     "pothole_to_normal": v["pothole_to_normal"], "crack_to_normal": v["crack_to_normal"]} for s, v in seeds.items()}
json.dump(res, open(os.path.join(OUT, "results.json"), "w"), ensure_ascii=False, indent=1)
