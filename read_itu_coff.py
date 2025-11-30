from pathlib import Path
from typing import Tuple
import numpy as np
import os

# def read_fof2_coeff(month: int,
#                     base_dir: str ="./"
#                     ) -> Tuple[np.ndarray, np.ndarray]:
#     """
#     读取 ITU P.1239 系数文件 itucofMM.txt 中 foF2 的 G 数组(if2)
#     和 Us,k 系数数组(xf2)。

#     参数:
#         month   : 月份 1..12
#         base_dir: 存放 itucofMM.txt 的目录

#     返回:
#         if2 : (10,)  int32   -- foF2 的 G 数组 (k 信息)
#         xf2 : (13,76,2) float32 -- foF2 的 Us,k 系数数组
#     """
#     month_str = f"{month:02d}"
#     path = Path(base_dir) / f"itucof{month_str}.txt"

#     if not path.exists():
#         raise FileNotFoundError(f"Coefficient file not found: {path}")

#     def read_tag(f, expected: str) -> None:
#         """读一行并检查是否是期望的标签字符串."""
#         line = f.readline()
#         if not line:
#             raise EOFError(f"Unexpected EOF, expecting tag '{expected}'")
#         tag = line.strip()
#         if tag != expected:
#             raise ValueError(f"Tag mismatch: expected '{expected}', got '{tag}'")

#     def read_array(f, count: int, as_int: bool = False) -> np.ndarray:
#         """
#         从文件中顺序读取 count 个数字，返回为一维 numpy 数组。
#         不关心换行位置，只要凑够 count 个数就停止。
#         """
#         vals = []
#         while len(vals) < count:
#             line = f.readline()
#             if not line:
#                 raise EOFError(f"Unexpected EOF while reading {count} values")
#             stripped = line.strip()
#             if not stripped:
#                 continue  # 跳过空行
#             # 文件里一行可能有多个数字，用空格分割
#             for tok in stripped.split():
#                 vals.append(float(tok))
#                 if len(vals) == count:
#                     break

#         arr = np.array(vals, dtype=np.float32)
#         if as_int:
#             arr = arr.astype(np.int32)
#         return arr

#     with path.open("r", encoding="ascii", errors="ignore") as f:
#         # 读掉第一行 'month = %d ITU Ionospheric coefficients'
#         header = f.readline()
#         # 如有需要可以检查 header 中的月份是否和传入的 month 一致
#         # 这里简单略过

#         # ------------ Record 1 : foF2 ------------
#         # 对应 MATLAB: if2str = fgetl(fid); ... if2 = textscan(...,10,...)
#         read_tag(f, "if2(10)")
#         if2 = read_array(f, 10, as_int=True)   # -> (10,)

#         # 对应 MATLAB: xf2str = fgetl(fid); ... xf2 = textscan(...,1976,...)
#         read_tag(f, "xf2(13,76,2)")
#         xf2_flat = read_array(f, 13 * 76 * 2, as_int=False)  # -> (1976,)

#         # MATLAB/Fortran 是列主序，这里用 order='F' 保持一一对应
#         xf2 = xf2_flat.reshape((13, 76, 2), order="F")

#     return if2, xf2

def read_fof2_coeff(month: int, coeff_dir: str = "./"):
    """
    只读取 foF2 的 if2 和 xf2 系数（与 MATLAB read_ITU_coeff 的前半段对齐）
    返回：
        if2: shape (10,)
        xf2: shape (1976,)  —— 按文件顺序平铺
    """
    fname = os.path.join(coeff_dir, f"itucof{month:02d}.txt")
    if not os.path.exists(fname):
        raise FileNotFoundError(fname)

    with open(fname, "r") as f:
        # 第 1 行：month = ... 
        header = f.readline().strip()
        if not header.lower().startswith("month"):
            raise ValueError("文件开头不是 'month = ...' 这一行")

        # 第 2 行：if2(10)
        line = f.readline().strip()
        if line != "if2(10)":
            raise ValueError(f"期待 'if2(10)'，但读到 '{line}'")

        # 接下来的 10 个整数
        if2_vals = []
        while len(if2_vals) < 10:
            line = f.readline()
            if not line:
                raise ValueError("文件在 if2 数据前就结束了")
            for tok in line.split():
                if2_vals.append(int(tok))
                if len(if2_vals) == 10:
                    break
        if2 = np.array(if2_vals, dtype=int)

        # 下一行：xf2(13,76,2)
        line = f.readline().strip()
        if line != "xf2(13,76,2)":
            raise ValueError(f"期待 'xf2(13,76,2)'，但读到 '{line}'")

        # 接下来的 1976 个浮点数（13*76*2）
        xf2_vals = []
        while len(xf2_vals) < 1976:
            line = f.readline()
            if not line:
                raise ValueError("文件在 xf2 数据前就结束了")
            for tok in line.split():
                xf2_vals.append(float(tok))
                if len(xf2_vals) == 1976:
                    break
        xf2 = np.array(xf2_vals, dtype=float)

    return if2, xf2


if __name__ == "__main__":
    # 简单测试
    month = 1
    if2, xf2 = read_fof2_coeff(month)
    print(f"foF2 if2 shape: {if2.shape}, dtype: {if2.dtype}")
    print(f"foF2 xf2 shape: {xf2.shape}, dtype: {xf2.dtype}")
    print(if2)
    print(xf2[0,0,0])