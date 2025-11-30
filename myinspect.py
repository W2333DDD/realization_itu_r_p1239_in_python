# from read_itu_coff import read_fof2_coeff  # 你自己的函数

# if2, xf2 = read_fof2_coeff(1)
# print("if2:", if2)
# print("first 10 xf2:", xf2[0,0,1])
# print("len(xf2):", len(xf2))
# read_fof2_coeff.py
import os
import numpy as np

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

if2, xf2 = read_fof2_coeff(1)
print("if2:", if2)               # 应该是 [11 35 53 63 67 69 71 73 75  6]
print("len(xf2):", len(xf2))     # 必须是 1976
print("xf2 前 10 个:", xf2[:10])