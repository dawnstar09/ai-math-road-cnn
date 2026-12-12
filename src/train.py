"""모델 A(기본 CNN)와 모델 B(증강 + 드롭아웃)를 같은 조건으로 학습하고 테스트셋에서 비교한다."""
import os, sys, json, time, numpy as np
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import confusion_matrix, classification_report
OUT = sys.argv[1]; SEED = 42
d = np.load(os.path.join(OUT, "patches.npz"))
Xtr, ytr, Xva, yva, Xte, yte = (d[k] for k in ["X_train", "y_train", "X_val", "y_val", "X_test", "y_test"])
CLS = ["정상", "균열", "포트홀"]

def build(aug, drop, lr=1e-3):
    tf.keras.utils.set_random_seed(SEED)
    inp = keras.Input((128, 128, 3))
    x = layers.Rescaling(1 / 255)(inp)                       # x' = x / 255 (0~1 정규화)
    if aug:  # 도로 사진은 좌우가 바뀌어도 같은 도로, 밝기·대비는 날씨·시간·카메라마다 다름
        x = layers.RandomFlip("horizontal")(x)
        x = layers.RandomRotation(0.03)(x)                   # ±약 11°
        x = layers.RandomBrightness(0.15, value_range=(0, 1))(x)
        x = layers.RandomContrast(0.15)(x)
    for f in (16, 32, 64):
        x = layers.Conv2D(f, 3, padding="same", activation="relu")(x)
        x = layers.MaxPooling2D()(x)
    x = layers.Flatten()(x)
    x = layers.Dense(64, activation="relu")(x)
    if drop: x = layers.Dropout(drop)(x)
    out = layers.Dense(3, activation="softmax")(x)
    m = keras.Model(inp, out)
    m.compile(keras.optimizers.Adam(lr), "sparse_categorical_crossentropy", metrics=["accuracy"])
    return m

def evaluate(m):
    p = m.predict(Xte, verbose=0); yp = p.argmax(1)
    cm = confusion_matrix(yte, yp, labels=[0, 1, 2])
    rep = classification_report(yte, yp, target_names=CLS, output_dict=True, zero_division=0)
    loss = float(keras.losses.sparse_categorical_crossentropy(yte, p).numpy().mean())
    return {"cm": cm.tolist(), "acc": rep["accuracy"], "loss": loss,
            "per_class": {k: {"precision": rep[k]["precision"], "recall": rep[k]["recall"], "f1": rep[k]["f1-score"]} for k in CLS},
            "pothole_to_normal": int(cm[2, 0]), "crack_to_normal": int(cm[1, 0]), "n_per_class": int((yte == 0).sum())}, p

res = {}
for name, aug, drop in [("A", False, 0), ("B", True, 0.3)]:
    m = build(aug, drop); t = time.time()
    es = keras.callbacks.EarlyStopping("val_loss", patience=5, restore_best_weights=True)  # 증강을 쓰면 검증 손실이 들쭉날쭉해 3회는 너무 짧았음(1차 시도에서 1회차에 멈춤)
    h = m.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=40, batch_size=32, callbacks=[es], verbose=0)
    r, p = evaluate(m); r["history"] = {k: [float(v) for v in vs] for k, vs in h.history.items()}
    r["epochs"] = len(h.history["loss"]); r["best_epoch"] = int(np.argmin(h.history["val_loss"])) + 1
    r["train_sec"] = round(time.time() - t, 1); r["params"] = int(m.count_params())
    res[name] = r; np.save(os.path.join(OUT, f"prob_{name}.npy"), p); m.save(os.path.join(OUT, f"model_{name}.keras"))
    print(name, "acc", round(r["acc"], 3), "pothole->normal", r["pothole_to_normal"], "crack->normal", r["crack_to_normal"],
          "epochs", r["epochs"], "best", r["best_epoch"], "sec", r["train_sec"], flush=True)
json.dump(res, open(os.path.join(OUT, "results.json"), "w"), ensure_ascii=False, indent=1)
