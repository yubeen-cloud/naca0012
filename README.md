# naca0012 - KT-DeepONet

NACA 0012 천음속 버펫 유동장 단기 예측 코드 (인공지능융합특강 기말 프로젝트)

URANS(FOM) 결과의 짧은 앞부분(학습 구간)만 가지고 그 뒤 유동장(u, v, p)을 예측한다.
학습 구간에서 구한 DMD 고유값/모드를 DeepONet 의 trunk 로 고정하고,
신경망은 진폭, 감쇠, 주파수 보정과 비선형 잔차만 학습한다.

## 파일
- `kt_deeponet.py` : KT-DeepONet 모델, 학습, 예측 (파일 하나)
- `requirements.txt`

## 데이터
`data/data_case3.npz` 에 아래 배열이 있어야 한다.
- `X` : (스냅샷 수, 셀 수, 3) — u, v, p
- `t` : (스냅샷 수,) — 시간 [s]
- `area` : (셀 수,) — 셀 면적

데이터 파일은 용량(약 1.2 GB) 때문에 올리지 않았다.

## 실행
```
pip install -r requirements.txt
python kt_deeponet.py
```
`kt_deeponet.py` 위쪽 설정에서 `START`(예측 시작 시각), `L`(학습 구간 길이), `N_PRED`(예측 스텝 수)를 바꾸면 된다.
GPU 가 있으면 GPU 로, 없으면 CPU 로 돈다 (CPU 2코어에서 약 70 s, GPU 에서 약 10 s).

실행하면 예측 길이별(0.2, 0.4, 1, 2, 4 주기) 속도 오차를 KT-DeepONet 과 같은 랭크의 DMD 로 나눠서 출력하고,
`kt_pred.npz` 에 예측장 일부와 오차를 저장한다.

## 주요 설정값
| 항목 | 값 |
|---|---|
| POD 모드 | 256 |
| DMD 랭크 | Gavish–Donoho 임계값 |
| branch 입력 | 최근 스냅샷 4개 (5 스텝 간격), POD 계수 16개 |
| 잔차 | POD 계수 64개, 시간 기저 32개, 감쇠 폭 0.15 |
| 학습 | Adam, lr 1e-3, cosine, 4000 회 |
