"""(final_c.py용) bo.py와 같은 모델·학습 함수
베이지안 최적화(가우스 과정 + UCB)로 모델 B의 학습 조건 4개를 찾는다.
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
def data(OUT):
    d = np.load(os.path.join(OUT, "patches.npz")); return d["X_train"], d["y_train"], d["X_val"], d["y_val"]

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

def fit(m, Xtr, ytr, Xva, yva):
    es = keras.callbacks.EarlyStopping("val_loss", patience=5, restore_best_weights=True)
    h = m.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=40, batch_size=32, callbacks=[es], verbose=0)
    return h

