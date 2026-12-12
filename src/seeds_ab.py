"""공정한 비교: 모델 A·B도 C처럼 시드 1·2로 더 학습해 평균을 본다 (시드 42 결과는 results.json에 있음)"""
import os, sys, json, numpy as np
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import confusion_matrix, f1_score
OUT = sys.argv[1]; d = np.load(os.path.join(OUT, "patches.npz"))
Xtr, ytr, Xva, yva, Xte, yte = (d[k] for k in ["X_train", "y_train", "X_val", "y_val", "X_test", "y_test"])
def build(aug, drop, seed):
    tf.keras.utils.set_random_seed(seed)
    inp = keras.Input((128, 128, 3)); x = layers.Rescaling(1 / 255)(inp)
    if aug:
        x = layers.RandomFlip("horizontal")(x); x = layers.RandomRotation(0.03)(x)
        x = layers.RandomBrightness(0.15, value_range=(0, 1))(x); x = layers.RandomContrast(0.15)(x)
    for f in (16, 32, 64):
        x = layers.Conv2D(f, 3, padding="same", activation="relu")(x); x = layers.MaxPooling2D()(x)
    x = layers.Flatten()(x); x = layers.Dense(64, activation="relu")(x)
    if drop: x = layers.Dropout(drop)(x)
    m = keras.Model(inp, layers.Dense(3, activation="softmax")(x))
    m.compile(keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy", metrics=["accuracy"]); return m
res = json.load(open(os.path.join(OUT, "results.json")))
for name, aug, drop in [("A", False, 0), ("B", True, 0.3)]:
    runs = {"42": {"acc": res[name]["acc"], "macro_f1": float(np.mean([v["f1"] for v in res[name]["per_class"].values()])),
                   "pothole_to_normal": res[name]["pothole_to_normal"], "crack_to_normal": res[name]["crack_to_normal"]}}
    for seed in [1, 2]:
        m = build(aug, drop, seed)
        m.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=40, batch_size=32, verbose=0,
              callbacks=[keras.callbacks.EarlyStopping("val_loss", patience=5, restore_best_weights=True)])
        yp = m.predict(Xte, verbose=0).argmax(1); cm = confusion_matrix(yte, yp, labels=[0, 1, 2])
        runs[str(seed)] = {"acc": float((yp == yte).mean()), "macro_f1": float(f1_score(yte, yp, average="macro")),
                           "pothole_to_normal": int(cm[2, 0]), "crack_to_normal": int(cm[1, 0])}
        print(name, seed, runs[str(seed)], flush=True)
    res[name]["seed_runs"] = runs
json.dump(res, open(os.path.join(OUT, "results.json"), "w"), ensure_ascii=False, indent=1)
