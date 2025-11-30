import numpy as np

# foF2 = np.load("./F2_month01_SSN0.npy")
# i = int((30 - (-90)) / 1.5)  # ~80
# j = int((120 - (-180)) / 1.5)  # ~200
# t = 12  # 对应大约 UTC 12 点（T 数组你也可以打印出来确认）
# print(foF2.shape)
# print(foF2[i,j,t])

import numpy as np

F2 = np.load("F2_month01_SSN0_new.npy")
print(F2.shape)
print(F2[4,20,:])
