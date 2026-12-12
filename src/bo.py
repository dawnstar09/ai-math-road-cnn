"""베이지안 최적화(가우스 과정 + UCB)로 모델 B의 학습 조건 4개를 찾는다.
- 찾는 값: 학습률(로그), 드롭아웃, L2 규제(로그), 밝기·대비 증강 세기
- 점수: 검증셋 macro F1 (세 클래스 F1의 평균). 테스트셋은 여기서 한 번도 쓰지 않는다.
- 20회 = 무작위 5회 + 가우스 과정이 고른 15회
"""
import os, sys, json, time, numpy as np
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf, keras_tuner as kt
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from sklearn.metrics import f1_score
OUT = sys.argv[1]; MODE = sys.argv[2] if len(sys.argv) > 2 else "bayes"   # bayes | random (비교용)
d = np.load(os.path.join(OUT, "patches.npz"))
Xtr, ytr, Xva, yva = d["X_train"], d["y_train"], d["X_val"], d["y_val"]

def build(lr, drop, l2, aug, seed=42):
    tf.keras.utils.set_random_seed(seed)
    reg = regularizers.l2(l2)
    inp = keras.Input((128, 128, 3)); x = layers.Rescaling(1 / 255)(inp)
    x = layers.RandomFlip("horizontal")(x); x = layers.RandomRotation(0.03)(x)
    if aug > 0:
        x = layers.RandomBrightness(aug, value_range=(0, 1))(x); x = layers.RandomContrast(aug)(x)
    for f in (16, 32, 64):
        x = layers.Conv2D(f, 3, padding="same", activation="relu", kernel_regularizer=reg)(x); x = layers.MaxPooling2D()(x)
    x = layers.Flatten()(x); x = layers.Dense(64, activation="relu", kernel_regularizer=reg)(x)
    if drop > 0: x = layers.Dropout(drop)(x)
    out = layers.Dense(3, activation="softmax")(x)
    m = keras.Model(inp, out)
    m.compile(keras.optimizers.Adam(lr), "sparse_categorical_crossentropy", metrics=["accuracy"])
    return m

def fit(m):
    es = keras.callbacks.EarlyStopping("val_loss", patience=5, restore_best_weights=True)
    h = m.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=40, batch_size=32, callbacks=[es], verbose=0)
    return h

LOG = []
class T(kt.Tuner):
    def run_trial(self, trial, *a, **k):
        hp = trial.hyperparameters
        p = dict(lr=hp.Float("lr", 1e-4, 3e-3, sampling="log"), drop=hp.Float("drop", 0.0, 0.5),
                 l2=hp.Float("l2", 1e-5, 1e-2, sampling="log"), aug=hp.Float("aug", 0.0, 0.4))
        t = time.time(); m = build(**p); h = fit(m)
        f1 = float(f1_score(yva, m.predict(Xva, verbose=0).argmax(1), average="macro"))
        LOG.append({"trial": len(LOG) + 1, **p, "val_macro_f1": f1, "epochs": len(h.history["loss"]), "sec": round(time.time() - t, 1)})
        print(json.dumps(LOG[-1]), flush=True)
        json.dump(LOG, open(os.path.join(OUT, f"{MODE}_trials.json"), "w"), indent=1)
        return {"val_macro_f1": f1}

obj = kt.Objective("val_macro_f1", "max")
if MODE == "bayes":   # beta: UCB의 탐색 비중(μ + β·σ). 기본값 2.6 그대로
    oracle = kt.oracles.BayesianOptimizationOracle(objective=obj, max_trials=20, num_initial_points=5, beta=2.6, seed=42)
else:
    oracle = kt.oracles.RandomSearchOracle(objective=obj, max_trials=20, seed=42)
tuner = T(oracle=oracle, directory=os.path.join(OUT, "kt"), project_name=MODE, overwrite=True)
tuner.search()
best = max(LOG, key=lambda r: r["val_macro_f1"]); print("BEST", json.dumps(best))
