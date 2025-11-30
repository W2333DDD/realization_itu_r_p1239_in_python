import numpy as np
from typing import Tuple

def ajbj(lat_d: float,
         long_d: float,
         U: np.ndarray,
         X: float,
         k: np.ndarray
         ) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Python 版 ajbj.m

    参数
    ----
    lat_d : float
        地理纬度（度）
    long_d : float
        地理经度（度）
    U : np.ndarray
        ITU 系数矩阵，形状约为 (K, Ncols)
    X : float
        修改磁倾角（弧度）
    k : array_like
        长度 10 的整数数组，对应 MATLAB 中的 if2 / k 数组

    返回
    ----
    a0 : float
        a0(lambda, theta)
    aj : np.ndarray, shape (H,)
        a_j(lambda, theta)
    bj : np.ndarray, shape (H,)
        b_j(lambda, theta)
    Gk : np.ndarray, shape (K,)
        地理基函数 G_k(lambda, theta)，0-based
    """

    # 经纬度 -> 弧度
    lat_r = np.deg2rad(lat_d)
    long_r = np.deg2rad(long_d)

    sin_dip = np.sin(X)
    cos_lat = np.cos(lat_r)
    sin_long = np.sin(long_r)
    cos_long = np.cos(long_r)

    # k 转成 1-based 索引形式：k1[1..10] 使用
    k = np.asarray(k, dtype=int).ravel()
    if k.size != 10:
        raise ValueError("k must have length 10 (k(1..8), ?, order).")
    k1 = np.zeros(11, dtype=int)
    k1[1:11] = k

    # 最大经向阶 m = k(10)
    order = k1[10] + 2  # 对应 MATLAB: order = k(10)+2

    # 构造 m(i), n(i)
    m = np.zeros(order + 2, dtype=int)   # 1..order+1 用
    n = np.zeros(order + 1, dtype=int)   # 1..order 用

    for i in range(1, order + 2):
        m[i] = k1[i] + 2
    for i in range(1, order + 1):
        n[i] = m[i + 1] - 1

    # Gk 的最大索引就是 n(order)
    K = n[order]

    # 1-based Gk
    Gk1 = np.zeros(K + 1, dtype=float)

    # Gk(1) = 1
    Gk1[1] = 1.0
    # 接下来的 k(1) 个元素是 sin_dip 的幂
    for i in range(2, k1[1] + 2):
        Gk1[i] = sin_dip**(i - 1)

    # 生成 Table 1 的经向项
    sum_s = 0.0
    sum_c = 1.0
    cos_lat_n = 1.0

    for j in range(1, order + 1):
        # 递推 cos(j*lon)、sin(j*lon)
        temp = sum_s
        sum_s = sin_long * sum_c + cos_long * sum_s
        sum_c = cos_long * sum_c - sin_long * temp

        # 递推 cos^p(lat)
        cos_lat_n *= cos_lat

        i_start = m[j]
        i_end = n[j]

        # MATLAB: for i = m(j):2:n(j)
        for i in range(i_start, i_end + 1, 2):
            # sin^q(X)，指数每步 +1
            sin_dip_n = sin_dip ** ((i - i_start) // 2)
            Gk1[i] = sin_dip_n * cos_lat_n * sum_c
            if i + 1 <= K:
                Gk1[i + 1] = sin_dip_n * cos_lat_n * sum_s

    # 检查 U 行数
    U = np.asarray(U, dtype=float)
    if U.shape[0] < K:
        raise ValueError(f"U must have at least {K} rows, got {U.shape[0]}")

    # 做一个 1-based 的 U1
    U1 = np.zeros((K + 1, U.shape[1] + 1), dtype=float)
    U1[1:K + 1, 1:U.shape[1] + 1] = U[:K, :]

    # a0(lambda, theta)
    a0 = 0.0
    for i in range(1, n[order] + 1):
        a0 += U1[i, 1] * Gk1[i]

    # aj, bj：j = 1..order-2
    H = order - 2
    aj = np.zeros(H, dtype=float)
    bj = np.zeros(H, dtype=float)

    for j in range(1, order - 1):
        a_sum = 0.0
        b_sum = 0.0
        for i in range(1, n[order] + 1):
            a_sum += U1[i, 2 * j + 1] * Gk1[i]
            b_sum += U1[i, 2 * j] * Gk1[i]
        aj[j - 1] = a_sum
        bj[j - 1] = b_sum

    # 返回 0-based 的 Gk
    return a0, aj, bj, Gk1[1:]
