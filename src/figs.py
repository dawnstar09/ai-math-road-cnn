"""보고서·포스터용 그림"""
import os, sys, json, numpy as np, cv2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, koreanize_matplotlib  # noqa
from matplotlib.patches import Rectangle
OUT = sys.argv[1]; ROOT = sys.argv[2]; FIG = os.path.join(OUT, "figs"); os.makedirs(FIG, exist_ok=True)
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"; BLUE, ORANGE, RED, GRAY = "#6aabf1", "#1f3a5f", "#ec4647", "#bdbdbd"
plt.rcParams.update({"axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11, "axes.titlecolor": INK})
CLS = ["정상", "균열", "포트홀"]
d = np.load(os.path.join(OUT, "patches.npz")); res = json.load(open(os.path.join(OUT, "results.json")))
MODELS = [m for m in "ABC" if m in res]; NAME = {"A": "모델 A (기본)", "B": "모델 B (증강+드롭아웃)", "C": "모델 C (베이지안 최적화)"}
COL = {"A": GRAY, "B": BLUE, "C": ORANGE}

# 1. 클래스별 예시 패치
X, y = d["X_train"], d["y_train"]; rng = np.random.default_rng(7)
fig, ax = plt.subplots(3, 6, figsize=(9, 4.8))
for k in range(3):
    for j, i in enumerate(rng.choice(np.where(y == k)[0], 6, replace=False)):
        a = ax[k, j]; a.imshow(X[i]); a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values(): s.set_visible(False)
        if j == 0: a.set_ylabel(CLS[k], rotation=0, ha="right", va="center", fontsize=12, color=INK)
fig.suptitle("학습용 패치 예시 (128×128, 무작위 추출 seed=7)", color=INK, fontsize=11)
fig.tight_layout(); fig.savefig(f"{FIG}/f1_samples.png", dpi=200, bbox_inches="tight", pad_inches=0.15); plt.close(fig)

# 2. 지역 근거: 대전 도로시설물 민원 많은 곳 (2024년 국민신문고, 대전시 분석)
loc = [("도마교", 26), ("갑천대교", 15), ("한밭지하차도", 15), ("갈마지하차도", 13), ("미래남교(보도)", 8), ("복수교(보도)", 7)][::-1]
fig, a = plt.subplots(figsize=(6.4, 3.2))
bars = a.barh([n for n, _ in loc], [v for _, v in loc], color=[ORANGE if n == "도마교" else GRAY for n, _ in loc], height=0.6)
for b, (n, v) in zip(bars, loc): a.text(v + 0.4, b.get_y() + b.get_height() / 2, f"{v}건", va="center", color=INK, fontsize=10)
a.set_xlabel("민원 건수"); a.grid(axis="x", color=GRID, lw=0.8); a.set_axisbelow(True); a.set_xlim(0, 30)
a.set_title("대전 도로시설물 민원이 많은 곳 (2024년, 국민신문고)", loc="left")
fig.text(0.01, 0.01, "자료: 대전시 도로시설물 민원 597건 분석(포트홀 219건이 최다 유형), KPI뉴스 2025.5.19.", fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(f"{FIG}/f2_local.png", dpi=200, bbox_inches="tight", pad_inches=0.15); plt.close(fig)

# 3. 학습 곡선 (검증 손실)
fig, a = plt.subplots(figsize=(6.4, 3.4))
for m in MODELS:
    h = res[m]["history"]["val_loss"]; e = np.arange(1, len(h) + 1)
    a.plot(e, h, color=COL[m], lw=2, marker="o", ms=3); b = res[m]["best_epoch"]
    a.plot([b], [h[b - 1]], "o", ms=8, mfc="white", mec=COL[m], mew=2)
    a.text(e[-1] + 0.3, h[-1], m, color=INK, va="center", fontsize=10, fontweight="bold")
a.set_xlabel("에포크"); a.set_ylabel("검증 손실 (교차 엔트로피)"); a.grid(color=GRID, lw=0.8); a.set_axisbelow(True)
a.set_title("검증 손실 변화 · 흰 원 = 가장 낮았던 지점(이 가중치로 복원)", loc="left")
a.legend([plt.Line2D([], [], color=COL[m], lw=2) for m in MODELS], [NAME[m] for m in MODELS], frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(f"{FIG}/f3_curves.png", dpi=200, bbox_inches="tight", pad_inches=0.15); plt.close(fig)

# 4. 혼동행렬
fig, axs = plt.subplots(1, len(MODELS), figsize=(3.6 * len(MODELS), 3.6))
axs = np.atleast_1d(axs); n = res["A"]["n_per_class"]
for a, m in zip(axs, MODELS):
    cm = np.array(res[m]["cm"]); a.imshow(cm, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#9dc8f7", "#1b64be"]), vmin=0, vmax=n)
    for i in range(3):
        for j in range(3): a.text(j, i, cm[i, j], ha="center", va="center", fontsize=12, color="white" if cm[i, j] > n * 0.55 else INK)
    for (i, j) in [(1, 0), (2, 0)]: a.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=RED, lw=2.5))
    a.set_xticks(range(3), CLS); a.set_yticks(range(3), CLS); a.set_xlabel("예측"); a.set_ylabel("실제")
    a.set_title(f"{NAME[m]}\n정확도 {res[m]['acc']:.3f}", fontsize=10)
    for s in a.spines.values(): s.set_visible(False)
fig.text(0.01, 0.01, f"테스트 {3 * n}장(클래스별 {n}장) · 빨간 칸 = 실제 파손을 '정상'으로 놓친 경우(파손 미탐)", fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(f"{FIG}/f4_cm.png", dpi=200, bbox_inches="tight", pad_inches=0.15); plt.close(fig)

# 5. 베이지안 최적화 과정
p = os.path.join(OUT, "bayes_trials.json")
if os.path.exists(p):
    T = json.load(open(p)); t = [r["trial"] for r in T]; f = [r["val_macro_f1"] for r in T]
    fig, a = plt.subplots(figsize=(6.4, 3.4))
    a.axvspan(0.5, 5.5, color="#f3f3f3", lw=0); a.text(3, max(f) + 0.02, "처음 5회\n(기본값 1 + 무작위 4)", ha="center", va="bottom", color=INK2, fontsize=9)
    a.scatter(t[:5], f[:5], s=36, color=GRAY, zorder=3, ec="white", lw=1)
    a.scatter(t[5:], f[5:], s=36, color=BLUE, zorder=3, ec="white", lw=1, label="가우스 과정이 고른 조건")
    a.step(t, np.maximum.accumulate(f), where="post", color=ORANGE, lw=2, label="지금까지 최고 점수")
    pr = os.path.join(OUT, "random_trials.json")
    if os.path.exists(pr):
        R = json.load(open(pr)); a.step([r["trial"] for r in R], np.maximum.accumulate([r["val_macro_f1"] for r in R]), where="post", color=INK2, lw=1.5, ls="--", label="비교: 무작위 탐색만 20회")
    a.set_xlabel("시도 순서"); a.set_ylabel("검증 macro F1"); a.set_xticks(range(1, len(t) + 1, 2)); a.grid(color=GRID, lw=0.8); a.set_axisbelow(True)
    a.set_ylim(top=max(f) + 0.12)
    a.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3); a.set_title("베이지안 최적화 20회 (테스트셋은 쓰지 않음)", loc="left")
    fig.tight_layout(); fig.savefig(f"{FIG}/f5_bo.png", dpi=200, bbox_inches="tight", pad_inches=0.15); plt.close(fig)

# 6. 사진 한 장을 40칸으로 나눠 판정한 지도 (테스트 구간 사진)
best = "C" if "C" in res else MODELS[-1]
import tensorflow as tf
model = tf.keras.models.load_model(os.path.join(OUT, f"model_{best}.keras"))
info = json.load(open(os.path.join(OUT, "prep_info.json"))); tg = set(info["test"]["groups"])
cands = [n for n in sorted(os.listdir(ROOT)) if n.split("_")[3] in tg]
def load(n, k): return cv2.imread(os.path.join(ROOT, n, f"{n}_{k}.png"), cv2.IMREAD_GRAYSCALE) > 127
scores = [(load(n, "POTHOLE").mean() + 0.3 * load(n, "CRACK").mean(), n) for n in cands[::3]]
name = max(scores)[1]
img = cv2.cvtColor(cv2.imread(os.path.join(ROOT, name, f"{name}_RAW.jpg")), cv2.COLOR_BGR2RGB); H, W = img.shape[:2]
P = 128; tiles = [img[r*P:(r+1)*P, c*P:(c+1)*P] for r in range(H // P) for c in range(W // P)]
pred = model.predict(np.array(tiles), verbose=0)
lane = load(name, "LANE"); ph = load(name, "POTHOLE"); cr = load(name, "CRACK")
fig, axs = plt.subplots(1, 2, figsize=(11, 3.9))
gt = img.copy(); gt[cr] = (236, 70, 71); gt[ph] = (37, 125, 224)
axs[0].imshow(gt); axs[0].set_title("정답 마스크 (빨강 = 균열, 파랑 = 포트홀)", loc="left")
axs[1].imshow(img); axs[1].set_title(f"{NAME[best]}의 칸별 판정 (도로가 80% 이상인 칸만 표시)", loc="left")
ccol = {1: RED, 2: "#257de0"}
for idx, pv in enumerate(pred):
    r, c = divmod(idx, W // P); k = int(pv.argmax())
    if lane[r*P:(r+1)*P, c*P:(c+1)*P].mean() < 0.8: continue
    if k: axs[1].add_patch(Rectangle((c*P + 3, r*P + 3), P - 6, P - 6, fill=False, ec=ccol[k], lw=2.2))
    axs[1].text(c*P + 6, r*P + 20, f"{CLS[k]} {pv.max():.2f}", color="white", fontsize=7, bbox=dict(fc="#00000088", ec="none", pad=1))
for a in axs: a.set_xticks([]); a.set_yticks([])
fig.text(0.01, 0.01, f"테스트 구간 사진 {name} · 학습에 쓰지 않은 도로", fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(f"{FIG}/f6_gridmap.png", dpi=200, bbox_inches="tight", pad_inches=0.15); plt.close(fig)
print("figs done", os.listdir(FIG))
