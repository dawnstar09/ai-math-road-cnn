"""모델 C 가중치를 웹(JS)용 JSON으로 내보낸다.
완전연결 층(16,384×64, 전체의 98%)만 8비트 정수로 줄이고(열마다 배율 1개), 나머지는 실수 그대로 둔다.
줄인 가중치로 다시 계산해 테스트셋 판정이 원래 모델과 얼마나 같은지 확인한다."""
import os, sys, json, base64, numpy as np
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import tensorflow as tf
OUT = sys.argv[1]; WEB = sys.argv[2]
m = tf.keras.models.load_model(os.path.join(OUT, "model_C.keras"))
W = {l.name: l.get_weights() for l in m.layers if l.get_weights()}
k1, b1 = W["conv2d"]; k2, b2 = W["conv2d_1"]; k3, b3 = W["conv2d_2"]; d1, db1 = W["dense"]; d2, db2 = W["dense_1"]
scale = np.abs(d1).max(0) / 127.0                     # 열(출력 뉴런)마다 배율
q = np.clip(np.round(d1 / scale), -127, 127).astype(np.int8)
def f32(a): return base64.b64encode(np.ascontiguousarray(a, np.float32).tobytes()).decode()
pack = {"k1": f32(k1), "b1": f32(b1), "k2": f32(k2), "b2": f32(b2), "k3": f32(k3), "b3": f32(b3),
        "d1q": base64.b64encode(q.tobytes()).decode(), "d1s": f32(scale), "db1": f32(db1), "d2": f32(d2), "db2": f32(db2)}
json.dump(pack, open(os.path.join(WEB, "weights.json"), "w"))
# 검증: numpy로 순전파(웹과 같은 계산)를 직접 구현해 Keras 결과와 비교
def conv(x, k, b):
    H, Wd, C = x.shape; p = np.pad(x, ((1, 1), (1, 1), (0, 0)))
    out = np.zeros((H, Wd, k.shape[3]), np.float32)
    for i in range(3):
        for j in range(3): out += p[i:i+H, j:j+Wd] @ k[i, j]
    return np.maximum(out + b, 0)
def pool(x): H, Wd, C = x.shape; return x.reshape(H // 2, 2, Wd // 2, 2, C).max((1, 3))
def fwd(img, dense):
    x = img.astype(np.float32) / 255
    x = pool(conv(x, k1, b1)); x = pool(conv(x, k2, b2)); x = pool(conv(x, k3, b3))
    h = np.maximum(x.reshape(-1) @ dense + db1, 0); z = h @ d2 + db2; e = np.exp(z - z.max()); return e / e.sum()
d = np.load(os.path.join(OUT, "patches.npz")); X, y = d["X_test"], d["y_test"]
pk = np.load(os.path.join(OUT, "prob_C.npy"))
deq = q.astype(np.float32) * scale
pn = np.array([fwd(x, d1) for x in X]); pq = np.array([fwd(x, deq) for x in X])
print("numpy float vs keras max|diff|", float(np.abs(pn - pk).max()))
print("8bit vs keras: argmax agree", float((pq.argmax(1) == pk.argmax(1)).mean()), "max|diff|", float(np.abs(pq - pk).max()))
print("acc keras", float((pk.argmax(1) == y).mean()), "acc 8bit", float((pq.argmax(1) == y).mean()))
np.save(os.path.join(WEB, "ref_probs_first8.npy"), pq[:8]); np.save(os.path.join(WEB, "ref_patches_first8.npy"), X[:8])
print("weights.json KB", os.path.getsize(os.path.join(WEB, "weights.json")) // 1024)
