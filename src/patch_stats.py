"""각 도로 사진을 128×128 칸(가로 8 × 세로 5 = 40칸)으로 나누고,
칸마다 도로(LANE)·균열(CRACK)·포트홀(POTHOLE) 마스크가 차지하는 비율을 계산한다."""
import os, sys, numpy as np, cv2
root = sys.argv[1]; out = sys.argv[2]
P = 128
rows = []
for name in sorted(os.listdir(root)):
    base = os.path.join(root, name, name)
    m = {}
    for k in ("LANE", "CRACK", "POTHOLE"):
        a = cv2.imread(f"{base}_{k}.png", cv2.IMREAD_GRAYSCALE)
        m[k] = (a > 127).astype(np.float32)
    H, W = m["LANE"].shape
    for r in range(H // P):
        for c in range(W // P):
            sl = (slice(r*P, (r+1)*P), slice(c*P, (c+1)*P))
            rows.append((name, r, c, m["LANE"][sl].mean(), m["CRACK"][sl].mean(), m["POTHOLE"][sl].mean()))
names = np.array([x[0] for x in rows]); arr = np.array([x[1:] for x in rows], dtype=np.float32)
np.savez(out, names=names, arr=arr)
print(len(rows), "patches from", len(set(names)), "images")
