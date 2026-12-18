# KT-DeepONet (Koopman-trunk DeepONet)
# 버펫 유동장 단기 예측용 코드
#
# 하는 일
#   1) 학습 구간(시작 시각 직전 L초) 스냅샷만 가지고 POD -> DMD 를 구한다
#   2) DMD 고유값/모드를 DeepONet 의 trunk(시간 기저)로 고정한다
#   3) branch 신경망은 진폭, 감쇠, 주파수 보정량과 비선형 잔차만 학습한다
#   4) 학습 구간 마지막 스냅샷에서 출발해서 n 스텝 뒤까지 한 번에 예측한다
#
# 수정 기록
#   - 1판: DMD 예측 + 신경망 잔차 보정 (진폭 보정만 있었음)
#   - |lambda| <= 1 로 고유값을 묶는 부분 추가 (시작 0.50 s 에서 DMD 가 발산해서)
#   - 2판: 진폭을 최근 스냅샷 4개로 최소제곱으로 구하게 바꿈 (원래는 마지막 스냅샷 하나만 씀)
#   - 2판: 감쇠, 주파수 보정 추가
#   - DMD 랭크를 Gavish-Donoho 임계값으로 고르게 바꿈
#     (원래는 학습 구간 앞 80%로 맞추고 뒤 20%로 검증했는데, 구간이 짧으면 랭크가 자꾸 바뀌어서)
#   - 잔차 감쇠 폭(taper)을 0.5 -> 0.15 로 줄임 (예측 길이가 길 때 오차가 줄어서)
#
# 사용법
#   python kt_deeponet.py
#   (아래 설정 부분에서 데이터 경로, 시작 시각, 학습 구간 길이를 바꾸면 됨)

import time
import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------
# 설정
# ---------------------------------------------------------------
DATA_FILE = "data/data_case3.npz"   # X(스냅샷수, 셀수, 3[u,v,p]), t, area 가 들어있는 파일
START = 0.40          # 예측 시작 시각 [s]
L = 0.1               # 학습 구간 길이 [s]
N_PRED = 400          # 예측 스텝 수 (400 스텝 = 0.2 s = 약 4 주기)
DT = 5e-4             # 스냅샷 간격 [s]
SEED = 0

N_POD = 256           # POD 모드 개수
N_IN = 16             # branch 입력으로 쓰는 POD 계수 개수
N_RES = 64            # 비선형 잔차를 붙이는 POD 계수 개수
N_PSI = 32            # 잔차용 시간 기저 개수
N_HIST = 4            # branch 입력 스냅샷 개수 (최근 4개)
HIST_STEP = 5         # 입력 스냅샷 사이 간격 (5 스텝)
ITERS = 4000          # 학습 반복 횟수
LR = 1e-3             # 학습률
RES_PENALTY = 1e-3    # 잔차 크기 벌점
TAPER_W = 0.15        # 잔차 감쇠 폭 (학습한 최대 예측 길이 H 를 넘어가면 exp(-(tau/H-1)/0.15) 로 줄어듦)

device = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------
# DMD 관련 함수
# ---------------------------------------------------------------
def gd_rank(A):
    # Gavish-Donoho 최적 임계값으로 랭크 고르기 (잡음 크기를 모를 때 식)
    s = np.linalg.svd(A[:, :-1], compute_uv=False)
    m = A.shape[0]
    n = A.shape[1] - 1
    beta = min(m, n) / max(m, n)
    omega = 0.56 * beta ** 3 - 0.95 * beta ** 2 + 1.82 * beta + 1.43
    r = int(np.sum(s > omega * np.median(s)))
    if r < 4:
        r = 4
    return r


def fit_dmd(A, r):
    # exact DMD. A 는 (POD 계수 개수, 시간) 행렬
    U, s, Vh = np.linalg.svd(A[:, :-1], full_matrices=False)
    r = min(r, int(np.sum(s > 1e-8 * s[0])))
    U = U[:, :r]
    s = s[:r]
    V = Vh[:r].conj().T
    Atilde = U.T @ A[:, 1:] @ V / s
    lam, W = np.linalg.eig(Atilde)
    # 추가: 고유값 크기가 1 넘으면 1로 줄임 (발산 방지)
    lam = lam / np.maximum(1.0, np.abs(lam))
    Phi = A[:, 1:] @ V / s @ W
    return Phi, lam


def dmd_predict(Phi, lam, a0, n):
    # 마지막 상태 a0 에서 n 스텝 DMD 예측
    b = np.linalg.lstsq(Phi, a0.astype(complex), rcond=None)[0]
    k = np.arange(1, n + 1)
    out = Phi @ (b[:, None] * lam[:, None] ** k[None])
    return out.real.T


# ---------------------------------------------------------------
# 신경망
# ---------------------------------------------------------------
def make_mlp(sizes, zero_last=False):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.GELU())
    if zero_last:
        # 마지막 층을 0으로 -> 학습 시작할 때는 보정량이 0 이라서 DMD 랑 같게 시작함
        nn.init.zeros_(layers[-1].weight)
        nn.init.zeros_(layers[-1].bias)
    return nn.Sequential(*layers)


class KTDeepONet(nn.Module):
    def __init__(self, Phi, lam, a_std, H):
        super().__init__()
        r = len(lam)
        self.r = r
        self.H = H

        # DMD 모드와 고유값 (학습 안 함, 고정)
        self.Phi_re = torch.tensor(Phi.real, dtype=torch.float32, device=device)
        self.Phi_im = torch.tensor(Phi.imag, dtype=torch.float32, device=device)
        self.log_abs = torch.tensor(np.log(np.abs(lam) + 1e-12), dtype=torch.float32, device=device)
        self.angle = torch.tensor(np.angle(lam), dtype=torch.float32, device=device)

        # 수정(2판): 진폭 b 를 최근 스냅샷 4개로 최소제곱으로 구하기 위한 행렬
        # a(t0 - k*5) = Phi (b * lam^(-k*5)) 를 4개 쌓아서 pinv
        rows = []
        for k in range(N_HIST):
            f = lam.astype(complex) ** (-k * HIST_STEP)
            f = f / np.maximum(1.0, np.abs(f) / 10)
            rows.append(Phi * f[None])
        M = np.linalg.pinv(np.concatenate(rows, 0))
        self.M_re = torch.tensor(M.real, dtype=torch.float32, device=device)
        self.M_im = torch.tensor(M.imag, dtype=torch.float32, device=device)

        self.a_std = torch.tensor(a_std, dtype=torch.float32, device=device)
        self.n_res = min(N_RES, len(a_std))

        # branch: 진폭 보정(2r) + 감쇠, 주파수 보정(2r)
        self.branch = make_mlp([N_IN * N_HIST, 256, 256, 4 * r], zero_last=True)
        # 잔차 계수
        self.res_coef = make_mlp([N_IN * N_HIST, 256, 256, self.n_res * N_PSI], zero_last=True)
        # 잔차용 시간 기저 psi(tau)
        self.psi = make_mlp([1, 128, 128, N_PSI])

    def forward(self, a_hist, tau):
        # a_hist: (배치, 4, POD계수) = [a(t0), a(t0-5), a(t0-10), a(t0-15)]
        # tau: (T,) 몇 스텝 뒤를 예측할지
        B = a_hist.shape[0]
        r = self.r
        flat = a_hist.reshape(B, -1)
        z_in = (a_hist[:, :, :N_IN] / self.a_std[:N_IN]).reshape(B, -1)

        # DMD 진폭
        b_re = flat @ self.M_re.T
        b_im = flat @ self.M_im.T

        g = self.branch(z_in)
        amp_re = 1 + 1.0 * torch.tanh(g[:, :r])            # 진폭 0~2배
        amp_im = 0.5 * torch.tanh(g[:, r:2 * r])
        damp = -3.0 * torch.sigmoid(g[:, 2 * r:3 * r] - 4)  # 추가 감쇠만 허용 (0 이하)
        freq = 0.5 * torch.tanh(g[:, 3 * r:])               # 주파수 보정

        # 복소수 곱 (b * 진폭보정)
        new_re = b_re * amp_re - b_im * amp_im
        new_im = b_re * amp_im + b_im * amp_re

        # 시간 기저 exp((log lam) tau + (damp + i freq) tau/H)
        t = tau.float()[None, :, None]
        u = t / self.H
        mag = torch.exp(self.log_abs[None, None] * t + damp[:, None] * u)
        ph = self.angle[None, None] * t + freq[:, None] * u
        e_re = mag * torch.cos(ph)
        e_im = mag * torch.sin(ph)

        c_re = new_re[:, None] * e_re - new_im[:, None] * e_im
        c_im = new_re[:, None] * e_im + new_im[:, None] * e_re
        out = c_re @ self.Phi_re.T - c_im @ self.Phi_im.T

        # 비선형 잔차 C * psi(tau) * taper(tau)
        uu = tau.float()[:, None] / self.H
        taper = torch.exp(-torch.clamp(uu - 1.0, min=0) / TAPER_W)   # 수정: 감쇠 폭 0.5 -> 0.15
        psi = torch.tanh(self.psi(uu)) * taper                        # (T, N_PSI)
        C = self.res_coef(z_in).view(-1, self.n_res, N_PSI)           # (B, n_res, N_PSI)
        res = torch.einsum("blp,tp->btl", C, psi) * self.a_std[:self.n_res]
        pad = torch.zeros(res.shape[0], res.shape[1], out.shape[2] - self.n_res, device=device)
        out = out + torch.cat([res, pad], -1)
        return out, res


# ---------------------------------------------------------------
# 학습 + 예측
# ---------------------------------------------------------------
def run_kt(X, area, i0, i1, n):
    """X[i0:i1] 로 학습하고, X[i1-1] 에서 출발해서 n 스텝 예측. (n, 셀수, 3) 반환"""
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    N = X.shape[1]
    sw = np.sqrt(area / area.sum()).astype(np.float32)   # 셀 면적 가중치

    # 학습 구간으로 정규화
    W = X[i0:i1]
    mean = W.mean(0)
    std = W.std((0, 1))
    Z = ((W - mean[None]) / std[None, None] * sw[None, :, None]).reshape(len(W), -1).T.astype(np.float64)

    # POD
    U = np.linalg.svd(Z, full_matrices=False)[0][:, :N_POD]
    A = U.T @ Z                      # (POD계수, 시간)
    nw = A.shape[1]

    # DMD (랭크는 GD 임계값)
    r = gd_rank(A)
    Phi, lam = fit_dmd(A, r)

    a_std = A.std(1) + 1e-8
    H = nw - 1                        # 학습 구간 안에서 학습할 수 있는 최대 예측 길이
    model = KTDeepONet(Phi, lam, a_std, H).to(device)

    At = torch.tensor(A.T, dtype=torch.float32, device=device)
    w = torch.tensor(1 / (a_std ** 2).mean(), dtype=torch.float32, device=device)
    opt = torch.optim.Adam(model.parameters(), LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ITERS)
    first = (N_HIST - 1) * HIST_STEP   # 입력 이력이 다 있는 첫 시점
    hist_idx = HIST_STEP * torch.arange(N_HIST, device=device)

    for it in range(ITERS):
        tau = torch.randint(1, H + 1, (16,), device=device)
        s0 = torch.randint(first, nw - 1, (128,), device=device)
        ok = (s0[:, None] + tau[None]) < nw          # 목표가 학습 구간 안에 있는 것만 사용
        target = At[torch.clamp(s0[:, None] + tau[None], max=nw - 1)]
        pred, res = model(At[s0[:, None] - hist_idx[None]], tau)
        mse = (((pred - target) ** 2 * w).mean(-1) * ok).sum() / ok.sum().clamp(min=1)
        loss = mse + RES_PENALTY * ((res / model.a_std[:model.n_res]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if it % 1000 == 0:
            print("  iter", it, "loss", loss.item())

    # 예측
    a0 = At[nw - 1 - hist_idx][None]
    tau = torch.arange(1, n + 1, device=device)
    with torch.no_grad():
        Pz = model(a0, tau)[0][0].cpu().numpy()

    def decode(Pz):
        Y = (U @ Pz.T).T.reshape(len(Pz), N, 3)
        return (Y / sw[None, :, None] * std[None, None] + mean[None]).astype(np.float32)

    kt = decode(Pz)
    dmd = decode(dmd_predict(Phi, lam, A[:, -1], n))   # 비교용: 보정 없는 DMD (같은 랭크)
    return kt, dmd, r


def vel_error(P, T, area, ref):
    # 면적 가중 속도 오차 / 기준 크기
    w = area / area.sum()
    return np.sqrt(np.sum(w[None, :, None] * (P[:, :, :2] - T[:, :, :2]) ** 2, axis=(1, 2))) / ref


# ---------------------------------------------------------------
if __name__ == "__main__":
    d = np.load(DATA_FILE)
    X = d["X"]
    t = d["t"]
    area = d["area"]

    i1 = int(np.argmin(np.abs(t - START)))
    i0 = i1 - int(round(L / DT))
    n = min(N_PRED, len(X) - i1)
    print("학습:", t[i0], "~", t[i1 - 1], "s  예측:", n, "스텝  device:", device)

    t_start = time.time()
    kt, dmd, r = run_kt(X, area, i0, i1, n)
    print("DMD 랭크:", r, " 걸린 시간: %.1f s" % (time.time() - t_start))

    # 오차 (기준 크기 = 평가 구간 변동의 면적가중 RMS, 학습 구간 평균 기준)
    T = X[i1:i1 + n]
    w = area / area.sum()
    mean = X[i0:i1].mean(0)
    ref = np.sqrt(np.mean([np.sum(w[:, None] * (x[:, :2] - mean[:, :2]) ** 2) for x in T]))
    e_kt = vel_error(kt, T, area, ref)
    e_dmd = vel_error(dmd, T, area, ref)
    for m, name in [(20, "0.2T"), (40, "0.4T"), (100, "1T"), (200, "2T"), (400, "4T")]:
        if m <= n:
            print("%5s  KT %.3f   DMD %.3f" % (name, e_kt[:m].mean(), e_dmd[:m].mean()))

    np.savez("kt_pred.npz", kt=kt[[19, 99, 199, n - 1]], err_kt=e_kt, err_dmd=e_dmd)
