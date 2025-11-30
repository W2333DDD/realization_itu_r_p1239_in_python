from scipy.io import loadmat
import numpy as np

# 1. 读 MAT 文件
mat = loadmat("ITU_foF2_01.mat")
F2_mat_all = mat["F2"]      # (24, 121, 241, 2)
print("MAT F2_all shape:", F2_mat_all.shape)

# 2. 拆出低 / 高 SSN
# 假定 [:, :, :, 0] 是低 SSN，[:, :, :, 1] 是高 SSN
F2_mat_low_tlatlon  = F2_mat_all[:, :, :, 0]   # (24, 121, 241)
F2_mat_high_tlatlon = F2_mat_all[:, :, :, 1]   # (24, 121, 241)

# 3. 轴顺序改成 (lat, lon, time) => (121, 241, 24)
F2_mat_low  = np.transpose(F2_mat_low_tlatlon,  (1, 2, 0))
F2_mat_high = np.transpose(F2_mat_high_tlatlon, (1, 2, 0))

print("MAT low  shape (lat,lon,time):", F2_mat_low.shape)
print("MAT high shape (lat,lon,time):", F2_mat_high.shape)
print(F2_mat_low[4,20,:])