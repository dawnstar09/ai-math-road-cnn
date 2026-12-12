"""첫 합성곱 층이 포트홀 칸에서 무엇에 반응하는지(특징 맵) 그림"""
import os, sys, numpy as np
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import tensorflow as tf, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, koreanize_matplotlib  # noqa
OUT = sys.argv[1]
m = tf.keras.models.load_model(os.path.join(OUT, "model_C.keras"))
d = np.load(os.path.join(OUT, "patches.npz")); X, y = d["X_test"], d["y_test"]
p = np.load(os.path.join(OUT, "prob_C.npy"))
i = int(np.argmax(np.where(y == 2, p[:, 2], -1)))          # 모델이 가장 확신한 포트홀 칸
sub = tf.keras.Model(m.input, m.get_layer("conv2d").output)
fm = sub(X[i:i+1], training=False).numpy()[0]               # 128×128×16
top = np.argsort(-fm.mean((0, 1)))[:4]
fig, ax = plt.subplots(1, 5, figsize=(10, 2.3))
ax[0].imshow(X[i]); ax[0].set_title(f"입력 (포트홀 {p[i, 2]:.2f})", fontsize=10)
for a, f in zip(ax[1:], top): a.imshow(fm[:, :, f], cmap="gray"); a.set_title(f"필터 {f}", fontsize=10)
for a in ax: a.set_xticks([]); a.set_yticks([]); [s.set_visible(False) for s in a.spines.values()]
fig.tight_layout(); fig.savefig(os.path.join(OUT, "figs", "f7_featuremap.png"), dpi=200, bbox_inches="tight", pad_inches=0.05)
print("patch", i, "filters", top.tolist())
