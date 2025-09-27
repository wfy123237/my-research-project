import matplotlib.pyplot as plt
import pandas as pd
plt.rcParams["font.family"] = "serif"          # 使用衬线字体
plt.rcParams["font.serif"] = ["Times New Roman"]  # 指定新罗马
plt.rcParams["mathtext.fontset"] = "stix"      # 数学公式字体同步
# 数据准备
data = {
    "Cooperation Type": [  "HHH"
,"HHM"
,"HMM"
,"MMM"
,"HHL"
,"HML"
,"MML"
,"HLL"
,"MLL"
,"LLL"
],
    "Total Adjustment Cost": [0.114,
0.149,
0.184,
0.219,
0.386,
0.421,
0.456,
0.658,
0.693,
0.93
],
    "Consensus Rounds": [1,
2,
3,
4,
5,
7,
8,
9,
10,
10
]
}
df = pd.DataFrame(data)

# 创建图表和双纵轴
fig, ax1 = plt.subplots(figsize=(12, 6))

# 绘制柱形图（轮次）
ax1.bar(df["Cooperation Type"], df["Consensus Rounds"], color="skyblue", alpha=0.7, label="Consensus Rounds")
ax1.set_xlabel("Cooperation Type Combinations")
ax1.set_ylabel("Consensus Rounds", color="skyblue")
ax1.tick_params(axis="y", labelcolor="skyblue")
ax1.set_ylim(0, 12)  # 纵轴范围扩展至12以容纳所有数据

# 绘制折线图（成本）
ax2 = ax1.twinx()
ax2.plot(df["Cooperation Type"], df["Total Adjustment Cost"], color="red", marker="o", linewidth=2, label="Total Adjustment Cost")
ax2.set_ylabel("Total Adjustment Cost", color="red")
ax2.tick_params(axis="y", labelcolor="red")
ax2.set_ylim(0, 1.0)  # 纵轴范围设置为0-1.0

# 添加标题和图例
fig.tight_layout()
fig.legend(loc="upper left", bbox_to_anchor=(0.1, 0.9))

plt.show()