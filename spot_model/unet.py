# -*- coding: utf-8 -*-
"""纯 NumPy 迷你 U-Net（CPU）——完整前向/反向，含整网梯度检查。"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def pad2d(x, p):
    return x if p == 0 else np.pad(x, ((0, 0), (p, p), (p, p), (0, 0)))


def conv2d_fwd(x, w, b):
    kh, kw, cin, cout = w.shape
    p = kh // 2
    xp = pad2d(x, p)
    cols = sliding_window_view(xp, (kh, kw), axis=(1, 2))       # (N,H,W,cin,kh,kw)
    cols = cols.transpose(0, 1, 2, 4, 5, 3).reshape(x.shape[0], x.shape[1], x.shape[2], -1)
    wm = w.reshape(-1, cout)
    y = np.einsum("nhwc,co->nhwo", cols, wm) + b
    return y, (xp, cols, wm, kh, kw, cin, cout)


def conv2d_bwd(dy, cache):
    xp, cols, wm, kh, kw, cin, cout = cache
    dw = np.einsum("nhwc,nhwo->co", cols, dy).reshape(kh, kw, cin, cout)
    db = dy.sum((0, 1, 2))
    dxc = np.einsum("nhwo,co->nhwc", dy, wm).reshape(dy.shape[0], dy.shape[1], dy.shape[2], kh, kw, cin)
    dx = np.zeros_like(xp)
    H, W = dy.shape[1], dy.shape[2]
    for i in range(kh):
        for j in range(kw):
            dx[:, i:i + H, j:j + W, :] += dxc[:, :, :, i, j, :]
    return dx[:, kh // 2:kh // 2 + H, kh // 2:kh // 2 + W, :], dw, db


class Conv:
    def __init__(self, cin, cout, k=3, scale=0.1):
        self.w = (np.random.randn(k, k, cin, cout) * scale).astype(np.float32)
        self.b = np.zeros(cout, np.float32)
        self.cache = None

    def fwd(self, x):
        y, self.cache = conv2d_fwd(x, self.w, self.b)
        return y

    def bwd(self, dy):
        return conv2d_bwd(dy, self.cache)


def relu(x):
    return np.maximum(x, 0)


def relu_bwd(dy, x):
    return dy * (x > 0)


def maxpool2(x):
    N, H, W, C = x.shape
    xr = x.reshape(N, H // 2, 2, W // 2, 2, C)
    y = xr.max(axis=(2, 4))
    xt = xr.transpose(0, 1, 3, 2, 4, 5)          # [N, H//2, W//2, 2(i), 2(j), C]
    xf = xt.reshape(N, H // 2, W // 2, 4, C)
    idx = xf.argmax(axis=3)  # k = i*2 + j
    return y, idx


def maxpool2_bwd(dy, idx, shape):
    N, H, W, C = shape
    dx = np.zeros((N, H, W, C), np.float32)
    dxr = dx.reshape(N, H // 2, 2, W // 2, 2, C)
    dy = dy.reshape(N, H // 2, 1, W // 2, 1, C)
    for k in range(4):
        i, j = k // 2, k % 2
        m = (idx == k)[:, :, None, :, None]  # (N,H//2,1,W//2,1)
        dxr[:, :, i, :, j, :] += (dy * m)[:, :, 0, :, 0, :]
    return dx


def upsample2(x):
    return np.repeat(np.repeat(x, 2, axis=1), 2, axis=2)


def upsample2_bwd(dy):
    return dy[:, 0::2, 0::2] + dy[:, 0::2, 1::2] + dy[:, 1::2, 0::2] + dy[:, 1::2, 1::2]


class Unet:
    def __init__(self, cin=4, c=8):
        self.c = c
        self.e1a = Conv(cin, c); self.e1b = Conv(c, c)
        self.e2a = Conv(c, 2 * c); self.e2b = Conv(2 * c, 2 * c)
        self.bn = Conv(2 * c, 4 * c)
        self.d2a = Conv(6 * c, 2 * c); self.d2b = Conv(2 * c, 2 * c)
        self.d1a = Conv(3 * c, c); self.d1b = Conv(c, c)
        self.head = Conv(c, 1, k=1)
        self.layers = [self.e1a, self.e1b, self.e2a, self.e2b, self.bn,
                       self.d2a, self.d2b, self.d1a, self.d1b, self.head]

    def fwd(self, x):
        h1 = self.e1a.fwd(x); a1 = relu(h1)
        h2 = self.e1b.fwd(a1); a1b = relu(h2)
        p1, i1 = maxpool2(a1b)
        h3 = self.e2a.fwd(p1); a2 = relu(h3)
        h4 = self.e2b.fwd(a2); a2b = relu(h4)
        p2, i2 = maxpool2(a2b)
        h5 = self.bn.fwd(p2); b = relu(h5)
        u2 = upsample2(b)
        c2 = np.concatenate([u2, a2b], -1)
        h6 = self.d2a.fwd(c2); r6 = relu(h6)
        h7 = self.d2b.fwd(r6); d2 = relu(h7)
        u1 = upsample2(d2)
        c1 = np.concatenate([u1, a1b], -1)
        h8 = self.d1a.fwd(c1); r8 = relu(h8)
        h9 = self.d1b.fwd(r8); d1 = relu(h9)
        logit = self.head.fwd(d1)
        self.ck = dict(h1=h1, a1b=a1b, i1=i1, h2=h2, h3=h3, a2b=a2b, i2=i2,
                       h4=h4, h5=h5, h6=h6, h7=h7, h8=h8, h9=h9, d1=d1, d2=d2,
                       p1=p1, p2=p2)
        return logit

    def bwd(self, dlogit):
        ck = self.ck
        g_d1, w, b = self.head.bwd(dlogit)
        g_d1 = relu_bwd(g_d1, ck["h9"])
        g_d1, w9, b9 = self.d1b.bwd(g_d1)
        g_d1 = relu_bwd(g_d1, ck["h8"])
        g_c1, w8, b8 = self.d1a.bwd(g_d1)
        du1, da1b = g_c1[..., :2 * self.c], g_c1[..., 2 * self.c:]
        g_d2 = upsample2_bwd(du1)
        g_d2 = relu_bwd(g_d2, ck["h7"])
        g_d2, w7, b7 = self.d2b.bwd(g_d2)
        g_d2 = relu_bwd(g_d2, ck["h6"])
        g_c2, w6, b6 = self.d2a.bwd(g_d2)
        du2, da2b = g_c2[..., :4 * self.c], g_c2[..., 4 * self.c:]
        g_b = upsample2_bwd(du2)
        g_b = relu_bwd(g_b, ck["h5"])
        g_p2, w5, b5 = self.bn.bwd(g_b)
        g_a2b = da2b + maxpool2_bwd(g_p2, ck["i2"], ck["a2b"].shape)
        g_a2b = relu_bwd(g_a2b, ck["h4"])
        g_a2, w4, b4 = self.e2b.bwd(g_a2b)
        g_a2 = relu_bwd(g_a2, ck["h3"])
        g_p1, w3, b3 = self.e2a.bwd(g_a2)
        g_a1b = da1b + maxpool2_bwd(g_p1, ck["i1"], ck["a1b"].shape)
        g_a1b = relu_bwd(g_a1b, ck["h2"])
        g_a1, w2, b2 = self.e1b.bwd(g_a1b)
        g_a1 = relu_bwd(g_a1, ck["h1"])
        g_x, w1, b1 = self.e1a.bwd(g_a1)
        return [(w1, b1), (w2, b2), (w3, b3), (w4, b4), (w5, b5),
                (w6, b6), (w7, b7), (w8, b8), (w9, b9), (w, b)]


if __name__ == "__main__":
    # 全网络方向导数检验（float64）
    rng = np.random.default_rng(0)
    net = Unet(cin=4, c=2)
    for L in net.layers:
        L.w = L.w.astype(np.float64)
        L.b = L.b.astype(np.float64)
    x = rng.standard_normal((1, 8, 12, 4)).astype(np.float64)
    logit = net.fwd(x)
    dlogit = rng.standard_normal(logit.shape).astype(np.float64)
    grads = net.bwd(dlogit)
    dirs = [(rng.standard_normal(L.w.shape), rng.standard_normal(L.b.shape)) for L in net.layers]
    eps = 1e-5
    bw = [L.w.copy() for L in net.layers]
    bb = [L.b.copy() for L in net.layers]
    L0 = float((net.fwd(x) * dlogit).sum())
    for L, (dw, db) in zip(net.layers, dirs):
        L.w = L.w + eps * dw; L.b = L.b + eps * db
    Lp = float((net.fwd(x) * dlogit).sum())
    for L, w0, b0 in zip(net.layers, bw, bb):
        L.w, L.b = w0, b0
    for L, (dw, db) in zip(net.layers, dirs):
        L.w = L.w - eps * dw; L.b = L.b - eps * db
    Lm = float((net.fwd(x) * dlogit).sum())
    for L, w0, b0 in zip(net.layers, bw, bb):
        L.w, L.b = w0, b0
    num = (Lp - Lm) / (2 * eps)
    ana = float(sum((g[0] * d[0]).sum() + (g[1] * d[1]).sum() for g, d in zip(grads, dirs)))
    rel = abs(num - ana) / max(abs(num), 1e-12)
    print(f"directional gradcheck rel = {rel:.2e}")
    assert rel < 1e-3, rel
    print("Unet gradcheck OK")
