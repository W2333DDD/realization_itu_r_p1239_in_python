import numpy as np
from typing import Tuple

# 假定你已经实现 / 导入这几个函数
from magfit import magfit
from read_itu_coff import read_fof2_coeff as read_ITU_coeff
from ajbj import ajbj


def p1239(month: int,
          sunspot_number: float,
          inc_deg: float = 1.5
          ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Python 版 ITU-R P.1239 数值映射：
    生成全球 1.5° 网格上 foF2、M(3000)F2 及相关量。

    参数
    ----
    month : int
        月份 1..12
    sunspot_number : float
        太阳黑子数 (R12 或等效 SSN)
    inc_deg : float, optional
        网格经纬度间隔（度）。原代码硬编码 1.5°，这里默认也是 1.5。

    返回
    ----
    F2 : (n_lat, n_lon, 25) foF2 (MHz)
    F2ZEROMUF : same shape, foF2 + gyro/2
    M3 : same shape, M(3000)F2
    F24KMUF : same shape, 24 km MUF ≈ 1.1 * foF2 * M3
    """

    # ---------- 1. 读取 ITU 系数 ----------
    #if2, xf2, ifm3, xfm3 = read_ITU_coeff(month)
    if2, xf2 = read_ITU_coeff(month)

    if2  = np.asarray(if2,  dtype=int).ravel()
    #ifm3 = np.asarray(ifm3, dtype=int).ravel()
    xf2  = np.asarray(xf2,  dtype=float).ravel()
    #xfm3 = np.asarray(xfm3, dtype=float).ravel()

    # ---------- 2. foF2 系数重排 & 按 SSN 插值 ----------
    # xf2 长度应为 1976 = 2 * 13 * 76
    if len(xf2) != 1976:
        raise ValueError(f"xf2 length must be 1976, got {len(xf2)}")

    LF2 = xf2[:988]      # 13 * 76
    HF2 = xf2[988:]      # 13 * 76

    # MATLAB: ULF2 = (reshape(LF2,13,76))';
    ULF2 = np.reshape(LF2, (13, 76), order='F').T   # 76 x 13
    UHF2 = np.reshape(HF2, (13, 76), order='F').T   # 76 x 13

    SSN    = float(sunspot_number)
    SUNMAX = min(SSN, 150.0)
    sun100 = 100.0 - SUNMAX

    # U_F2: (76, 13)
    U_F2 = (ULF2 * sun100 + UHF2 * SUNMAX) / 100.0

    # ---------- 3. M(3000)F2 系数重排 & 插值 ----------
#     if len(xfm3) != 882:
#         raise ValueError(f"xfm3 length must be 882, got {len(xfm3)}")

#     LM3 = xfm3[:441]     # 9 * 49
#     HM3 = xfm3[441:]     # 9 * 49

#     ULM3 = np.reshape(LM3, (9, 49), order='F').T    # 49 x 9
#     UHM3 = np.reshape(HM3, (9, 49), order='F').T    # 49 x 9

#     U_M3 = (ULM3 * sun100 + UHM3 * SUNMAX) / 100.0  # 49 x 9

    # ---------- 4. 经纬网格 ----------
    inc = float(inc_deg)

    # 检查 inc 是否是 180 或 360 的“整数分割”
    def _is_integer_div(x, d):
        val = x / d
        return np.isclose(val, round(val))

    if not (_is_integer_div(180.0, inc) or _is_integer_div(360.0, inc)):
        raise ValueError(
            f"Increment {inc} is not an integer divisor of 180 or 360 degrees"
        )

    n_lat  = int(1 + 180.0 / inc)   # 例如 121
    n_lon  = int(1 + 360.0 / inc)   # 例如 241

    lat_d  = -90.0  + np.arange(n_lat) * inc
    long_d = -180.0 + np.arange(n_lon) * inc

    # ---------- 5. 磁倾角 & 回旋频率（height = 300km） ----------
    height = 300.0
    dip     = np.zeros((n_lat, n_lon), dtype=float)
    gyrofrq = np.zeros((n_lat, n_lon), dtype=float)

    for i in range(n_lat):
        for j in range(n_lon):
            dip_ij, gyro_ij = magfit(lat_d[i], long_d[j], height)
            dip[i, j]     = dip_ij      # 弧度
            gyrofrq[i, j] = gyro_ij     # MHz

#     # ---------- 6. 时间角 T ----------
#     T = -np.pi + np.arange(25) * (2.0 * np.pi / 24.0)   # shape (25,)

#     # ---------- 7. 分配结果数组 ----------
#     F2        = np.zeros((n_lat, n_lon, 25), dtype=float)
#     F2ZEROMUF = np.zeros_like(F2)
#     M3        = np.zeros_like(F2)
#     F24KMUF   = np.zeros_like(F2)

#     # ---------- 8. foF2 数值映射 ----------
#     lat_rad = np.deg2rad(lat_d)

#     for t_idx in range(25):
#         t_angle = T[t_idx]

#         for i in range(n_lat):
#             cos_lat_i = np.cos(lat_rad[i])
#             # 防止 cos_lat 非常接近 0 时数值爆炸，可以加一点点 eps
#             denom_i = np.sqrt(max(cos_lat_i, 1e-12))

#             for j in range(n_lon):
#                 # modified dip X (P.1239 式 (4))
#                 mod_dip = np.arctan(dip[i, j] / denom_i)

#                 a0, aj_F2, bj_F2, _Gk = ajbj(
#                     lat_d[i], long_d[j], U_F2, mod_dip, if2
#                 )

#                 # 6 个谐波
#                 omega = 0.0
#                 for k_harm in range(1, 7):
#                     omega += (
#                         aj_F2[k_harm - 1] * np.cos(k_harm * t_angle)
#                         + bj_F2[k_harm - 1] * np.sin(k_harm * t_angle)
#                     )

#                 F2_ij = omega + a0
#                 F2[i, j, t_idx]        = F2_ij
#                 F2ZEROMUF[i, j, t_idx] = F2_ij + gyrofrq[i, j] / 2.0
    # ---------- 6. 时间角 T ----------
    # 官方 MAT 文件对应的是原来 T[1..24] 这 24 个角度
    # 即：T_i = -pi + i * 2π/24, i = 1..24
    T = -np.pi + (np.arange(1, 25) * (2.0 * np.pi / 24.0))  # shape (24,)

    # ---------- 7. 分配结果数组 ----------
    n_time = 24
    F2        = np.zeros((n_lat, n_lon, n_time), dtype=float)
    F2ZEROMUF = np.zeros_like(F2)
    M3        = np.zeros_like(F2)
    F24KMUF   = np.zeros_like(F2)

    # ---------- 8. foF2 数值映射 ----------
    lat_rad = np.deg2rad(lat_d)

    for t_idx, t_angle in enumerate(T):   # t_idx: 0..23
        for i in range(n_lat):
            cos_lat_i = np.cos(lat_rad[i])
            # 防止 cos_lat 非常接近 0
            denom_i = np.sqrt(max(cos_lat_i, 1e-12))

            for j in range(n_lon):
                # modified dip X (P.1239 式 (4))
                mod_dip = np.arctan(dip[i, j] / denom_i)

                a0, aj_F2, bj_F2, _Gk = ajbj(
                    lat_d[i], long_d[j], U_F2, mod_dip, if2
                )

                # 6 个谐波
                omega = 0.0
                for k_harm in range(1, 7):
                    omega += (
                        aj_F2[k_harm - 1] * np.cos(k_harm * t_angle)
                        + bj_F2[k_harm - 1] * np.sin(k_harm * t_angle)
                    )

                F2_ij = omega + a0
                F2[i, j, t_idx]        = F2_ij
                F2ZEROMUF[i, j, t_idx] = F2_ij + gyrofrq[i, j] / 2.0
        # 这里原 MATLAB 打印 GMT_hour = t，可以按需 print
        # print("GMT hour index:", t_idx+1)

    # # ---------- 9. M(3000)F2 数值映射 & 24km MUF ----------
    # for t_idx in range(25):
    #     t_angle = T[t_idx]

    #     for i in range(n_lat):
    #         cos_lat_i = np.cos(lat_rad[i])
    #         denom_i = np.sqrt(max(cos_lat_i, 1e-12))

    #         for j in range(n_lon):
    #             mod_dip = np.arctan(dip[i, j] / denom_i)

    #             a0, aj_M3, bj_M3, _Gk = ajbj(
    #                 lat_d[i], long_d[j], U_M3, mod_dip, ifm3
    #             )

    #             # 4 个谐波
    #             omega = 0.0
    #             for k_harm in range(1, 5):
    #                 omega += (
    #                     aj_M3[k_harm - 1] * np.cos(k_harm * t_angle)
    #                     + bj_M3[k_harm - 1] * np.sin(k_harm * t_angle)
    #                 )

    #             M3_ij = omega + a0
    #             M3[i, j, t_idx]      = M3_ij
    #             F24KMUF[i, j, t_idx] = 1.1 * F2[i, j, t_idx] * M3_ij

        # 原 MATLAB 里这里打印 t，可以按需打印
        # print("M3 hour index:", t_idx+1)

    #return F2, F2ZEROMUF, M3, F24KMUF
    return F2, F2ZEROMUF

F2_0, F2ZEROMUF = p1239(month=1, sunspot_number=0, inc_deg=1.5)
print("F2 shape:", F2_0.shape)
np.save("F2_month01_SSN0_new.npy", F2_0) 
F2_100, F2ZEROMUF = p1239(month=1, sunspot_number=100, inc_deg=1.5)
print("F2 shape:", F2_100.shape)
np.save("F2_month01_SSN100_new.npy", F2_100)
