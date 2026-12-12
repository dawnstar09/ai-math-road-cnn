// ===== 도로 칸 판정 CNN (모델 C) 순전파 =====
// 입력: 128×128 칸의 RGBA 화소 → 출력: [정상, 균열, 포트홀] 확률
// 계산 순서는 학습한 Keras 모델과 같다: x/255 → (합성곱 3×3 + ReLU → 2×2 최대 풀링) ×3 → 펼치기 → 완전연결 64 + ReLU → 완전연결 3 + Softmax
const RoadCNN = (() => {
  let K1, B1, K2, B2, K3, B3, D1Q, D1S, DB1, D2, DB2;
  function f32(b64) { const s = atob(b64), u = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i); return new Float32Array(u.buffer); }
  function i8(b64) { const s = atob(b64), u = new Int8Array(s.length); for (let i = 0; i < s.length; i++) u[i] = (s.charCodeAt(i) << 24) >> 24; return u; }
  function load(w) {
    K1 = f32(w.k1); B1 = f32(w.b1); K2 = f32(w.k2); B2 = f32(w.b2); K3 = f32(w.k3); B3 = f32(w.b3);
    D1Q = i8(w.d1q); D1S = f32(w.d1s); DB1 = f32(w.db1); D2 = f32(w.d2); DB2 = f32(w.db2);
  }
  // 합성곱: (I∗K)(y,x,f) = Σ_dy Σ_dx Σ_c I(y+dy−1, x+dx−1, c)·K(dy,dx,c,f) + b_f, 바깥은 0으로 채움(same) → ReLU = max(0, ·)
  function conv(inp, H, W, C, k, b, F) {
    const out = new Float32Array(H * W * F);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const o = (y * W + x) * F;
      for (let f = 0; f < F; f++) out[o + f] = b[f];
      for (let dy = 0; dy < 3; dy++) {
        const yy = y + dy - 1; if (yy < 0 || yy >= H) continue;
        for (let dx = 0; dx < 3; dx++) {
          const xx = x + dx - 1; if (xx < 0 || xx >= W) continue;
          const ii = (yy * W + xx) * C, kk = (dy * 3 + dx) * C * F;
          for (let c = 0; c < C; c++) {
            const v = inp[ii + c]; if (v === 0) continue;
            const kr = kk + c * F;
            for (let f = 0; f < F; f++) out[o + f] += v * k[kr + f];
          }
        }
      }
      for (let f = 0; f < F; f++) if (out[o + f] < 0) out[o + f] = 0;
    }
    return out;
  }
  // 2×2 최대 풀링: 네 값 중 가장 큰 값만 남겨 가로·세로를 절반으로
  function pool(inp, H, W, C) {
    const H2 = H >> 1, W2 = W >> 1, out = new Float32Array(H2 * W2 * C);
    for (let y = 0; y < H2; y++) for (let x = 0; x < W2; x++) for (let c = 0; c < C; c++) {
      const a = inp[((2 * y) * W + 2 * x) * C + c], b = inp[((2 * y) * W + 2 * x + 1) * C + c];
      const d = inp[((2 * y + 1) * W + 2 * x) * C + c], e = inp[((2 * y + 1) * W + 2 * x + 1) * C + c];
      out[(y * W2 + x) * C + c] = Math.max(a, b, d, e);
    }
    return out;
  }
  function predict(rgba) {             // rgba: 128*128*4 (Uint8ClampedArray)
    let x = new Float32Array(128 * 128 * 3);
    for (let i = 0, j = 0; i < 128 * 128; i++, j += 4) { x[i * 3] = rgba[j] / 255; x[i * 3 + 1] = rgba[j + 1] / 255; x[i * 3 + 2] = rgba[j + 2] / 255; }
    x = pool(conv(x, 128, 128, 3, K1, B1, 16), 128, 128, 16);
    x = pool(conv(x, 64, 64, 16, K2, B2, 32), 64, 64, 32);
    x = pool(conv(x, 32, 32, 32, K3, B3, 64), 32, 32, 64);   // 16×16×64 = 16,384개
    const acc = new Float32Array(64);                          // 완전연결: h_j = ReLU(b_j + s_j · Σ_i x_i·q_ij)
    for (let i = 0; i < 16384; i++) { const v = x[i]; if (v === 0) continue; const r = i * 64; for (let j = 0; j < 64; j++) acc[j] += v * D1Q[r + j]; }
    const h = new Float32Array(64);
    for (let j = 0; j < 64; j++) { const t = DB1[j] + D1S[j] * acc[j]; h[j] = t > 0 ? t : 0; }
    const z = [DB2[0], DB2[1], DB2[2]];
    for (let j = 0; j < 64; j++) for (let k = 0; k < 3; k++) z[k] += h[j] * D2[j * 3 + k];
    const mx = Math.max(...z), e = z.map(v => Math.exp(v - mx)), s = e[0] + e[1] + e[2];   // Softmax: p_k = e^{z_k} / Σ e^{z_j}
    return e.map(v => v / s);
  }
  return { load, predict };
})();
if (typeof module !== "undefined") module.exports = RoadCNN;
