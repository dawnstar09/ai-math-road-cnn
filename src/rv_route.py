"""로드뷰용 연속 사진 고르기: 테스트 구간 386RS124739(학습에 안 쓴 도로)의 사진을 위치 순서로 정렬하고,
파손 칸이 가장 많은 연속 100장면을 골라 rv/f/NNN.jpg와 칸별 정답(rv/route_base.json)을 만든다."""
import os, sys, json, numpy as np, cv2
ROOT, OUT = sys.argv[1], sys.argv[2]; P = 128; W = 100
ns = sorted([n for n in os.listdir(ROOT) if n.split("_")[3] == "386RS124739"], key=lambda n: int(n.split("_")[-1]))
def load(n, k): return cv2.imread(os.path.join(ROOT, n, f"{n}_{k}.png"), cv2.IMREAD_GRAYSCALE) > 127
gt = []
for n in ns:
    lane, cr, ph = load(n, "LANE"), load(n, "CRACK"), load(n, "POTHOLE"); g = []
    for r in range(5):
        for c in range(8):
            sl = (slice(r*P, (r+1)*P), slice(c*P, (c+1)*P))
            if lane[sl].mean() < 0.8: g.append(None); continue          # 도로가 아닌 칸
            a, b = cr[sl].mean(), ph[sl].mean()
            g.append(2 if b >= 0.05 else 1 if (a >= 0.01 and b == 0) else 0 if (a == 0 and b == 0) else -1)   # -1 = 애매한 칸
    gt.append(g)
cnt = np.array([sum(v in (1, 2) for v in g) for g in gt]); hole = np.array([sum(v == 2 for v in g) for g in gt])
s0 = max(range(len(ns) - W + 1), key=lambda s: cnt[s:s+W].sum() + 2 * hole[s:s+W].sum())
pos = [int(n.split("_")[-1]) for n in ns[s0:s0+W]]; os.makedirs(os.path.join(OUT, "f"), exist_ok=True)
for i, n in enumerate(ns[s0:s0+W]):
    im = cv2.imread(os.path.join(ROOT, n, n + "_RAW.jpg"))
    if im.shape[:2] != (640, 1024): im = cv2.resize(im, (1024, 640), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(OUT, "f", f"{i:03d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 80])
json.dump({"road": "386번 국도 시험 구간 (학습에 쓰지 않은 도로)", "source": "Passos 외(2020) Cracks and Potholes in Road Images",
           "frames": [{"f": f"f/{i:03d}.jpg", "name": n, "m": pos[i] - pos[0], "gt": gt[s0 + i]} for i, n in enumerate(ns[s0:s0+W])]},
          open(os.path.join(OUT, "route_base.json"), "w"), ensure_ascii=False)
