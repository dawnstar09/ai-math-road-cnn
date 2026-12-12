"""웹 판정기에 넣을 예시 사진 3장(학습에 안 쓴 테스트 구간)과 칸별 정답을 만든다."""
import os, sys, json, base64, numpy as np, cv2
OUT, ROOT, WEB = sys.argv[1:4]; P = 128
info = json.load(open(os.path.join(OUT, "prep_info.json"))); tg = info["test"]["groups"]
def load(n, k): return cv2.imread(os.path.join(ROOT, n, f"{n}_{k}.png"), cv2.IMREAD_GRAYSCALE) > 127
picks = []
for g in tg:   # 구간마다 포트홀이 가장 많은 사진 1장 (구간을 고르게 쓰려고)
    c = [n for n in sorted(os.listdir(ROOT)) if n.split("_")[3] == g]
    sc = [(load(n, "POTHOLE").mean() + 0.2 * load(n, "CRACK").mean(), n) for n in c[::2]]
    picks.append(max(sc)[1])
samples = []
for n in picks:
    img = cv2.imread(os.path.join(ROOT, n, f"{n}_RAW.jpg"))
    if img.shape[0] != 640: img = cv2.resize(img, (1024, 640), interpolation=cv2.INTER_AREA)
    lane, cr, ph = load(n, "LANE"), load(n, "CRACK"), load(n, "POTHOLE")
    H = lane.shape[0]; cells = []
    for r in range(5):
        for c in range(8):
            sl = (slice(r*P, min((r+1)*P, H)), slice(c*P, (c+1)*P))
            if r*P >= H or lane[sl].mean() < 0.8: cells.append(None); continue   # 도로가 아닌 칸
            a, b = cr[sl].mean(), ph[sl].mean()
            cells.append(2 if b >= 0.05 else 1 if (a >= 0.01 and b == 0) else 0 if (a == 0 and b == 0) else -1)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    samples.append({"name": n, "img": "data:image/jpeg;base64," + base64.b64encode(buf).decode(), "gt": cells})
    print(n, img.shape, len(buf) // 1024, "KB", cells)
json.dump(samples, open(os.path.join(WEB, "samples.json"), "w"))
