"""패치 라벨 정하기 → 도로 구간 단위로 학습/검증/테스트 분할 → 클래스 수 맞추기 → 128×128 패치 저장
라벨 기준 (근거는 보고서에 적음)
  정상  : 칸의 80% 이상이 도로, 균열·포트홀 픽셀 0
  균열  : 칸의 80% 이상이 도로, 균열 1% 이상, 포트홀 픽셀 0
  포트홀: 칸의 80% 이상이 도로, 포트홀 5% 이상
  (세 클래스 모두 도로 80% 이상으로 맞춤: 기준이 다르면 차선·갓길이 보이는 칸이 '파손'에만 몰려
   모델이 파손 대신 차선을 보고 판단하게 됨 → 1차 시도에서 실제로 발생)
  그 사이 애매한 칸(균열 0~1%, 포트홀 0~5%)은 라벨이 흔들리므로 뺀다
"""
import os, sys, json, numpy as np, cv2
root, stats, out = sys.argv[1], sys.argv[2], sys.argv[3]
P, SEED = 128, 42
z = np.load(stats); names = z["names"]; a = z["arr"]
r, c, lane, cr, ph = a[:, 0].astype(int), a[:, 1].astype(int), a[:, 2], a[:, 3], a[:, 4]
lab = np.full(len(a), -1)
lab[(lane >= 0.8) & (cr == 0) & (ph == 0)] = 0
lab[(lane >= 0.8) & (cr >= 0.01) & (ph == 0)] = 1
lab[(lane >= 0.8) & (ph >= 0.05)] = 2
keep = lab >= 0
names, r, c, lab = names[keep], r[keep], c[keep], lab[keep]
# 도로 구간 ID: 같은 구간의 사진은 5 m 간격으로 찍혀 서로 거의 겹치므로 같은 묶음으로 본다
grp = np.array([n.split("_")[3] for n in names])
print("labelled", np.bincount(lab), "groups", len(set(grp)))
# 도로 구간 단위 분할: 구간 하나만 테스트로 두면 그 도로의 아스팔트 색에 결과가 좌우되므로(1차 시도),
# 여러 구간이 섞이도록 무작위 배정을 200번 해 보고, 클래스별 비율이 목표(70/15/15)에 가장 가까운 배정을 고른다
G = sorted(set(grp)); cnt_g = {g: np.bincount(lab[grp == g], minlength=3) for g in G}
tot = np.bincount(lab, minlength=3); best = None
for t in range(200):
    rr = np.random.default_rng(t); order = rr.permutation(G); acc = {0: np.zeros(3), 1: np.zeros(3), 2: np.zeros(3)}; asg = {}
    for g in order:  # 목표 비율에서 가장 모자란 쪽에 넣기
        need = {s: np.array([0.70, 0.15, 0.15])[s] * tot - acc[s] for s in acc}
        s_ = max(acc, key=lambda s: (need[s] / tot).sum()); asg[g] = s_; acc[s_] += cnt_g[g]
    ngr = [sum(v == s for v in asg.values()) for s in range(3)]
    if min(ngr[1], ngr[2]) < 3: continue
    err = sum(abs(acc[s] / tot - [0.70, 0.15, 0.15][s]).sum() for s in acc)
    if best is None or err < best[0]: best = (err, asg)
split = np.array([best[1][g] for g in grp])
rng = np.random.default_rng(SEED); info = {}
sel = []
for s, sname in enumerate(["train", "val", "test"]):
    idx = np.where(split == s)[0]; cnt = np.bincount(lab[idx], minlength=3); n = cnt.min()
    info[sname] = {"before": cnt.tolist(), "after_each": int(n), "groups": sorted(set(grp[idx]))}
    for k in range(3):
        sel += [(i, sname) for i in rng.choice(idx[lab[idx] == k], n, replace=False)]
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "groups"} for k, v in info.items()}, ensure_ascii=False))
# 패치 잘라내기 (줄이지 않고 원래 해상도 128×128 그대로: 균열은 2~3픽셀 굵기라 줄이면 사라짐)
cache = {}
X = {s: [] for s in ["train", "val", "test"]}; Y = {s: [] for s in X}; META = {s: [] for s in X}
for i, s in sorted(sel, key=lambda t: names[t[0]]):
    n = names[i]
    if n not in cache:
        cache = {n: cv2.cvtColor(cv2.imread(os.path.join(root, n, n + "_RAW.jpg")), cv2.COLOR_BGR2RGB)}
    img = cache[n]; patch = img[r[i]*P:(r[i]+1)*P, c[i]*P:(c[i]+1)*P]
    X[s].append(patch); Y[s].append(lab[i]); META[s].append(f"{n}|{r[i]}|{c[i]}")
np.savez_compressed(out, **{f"X_{s}": np.array(X[s], np.uint8) for s in X}, **{f"y_{s}": np.array(Y[s]) for s in Y},
                    **{f"m_{s}": np.array(META[s]) for s in META})
json.dump(info, open(os.path.join(os.path.dirname(out), "prep_info.json"), "w"), ensure_ascii=False, indent=1)
print({s: len(Y[s]) for s in Y})
