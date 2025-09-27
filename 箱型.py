import matplotlib.pyplot as plt
import numpy as np
plt.rcParams["font.family"] = "serif"          # 使用衬线字体
plt.rcParams["font.serif"] = ["Times New Roman"]  # 指定新罗马
plt.rcParams["mathtext.fontset"] = "stix"      # 数学公式字体同步
plt.style.use('ggplot')

# 模拟数据生成（假设每个组合有10次实验的轮次数据）
np.random.seed(42)
combinations = ['HHH', 'HHM', 'HHL', 'HMM', 'HML', 'HLL', 'MMM', 'MML', 'MLL', 'LLL']
rounds_means = [1, 2, 5, 3, 7, 9, 4, 8, 10, 10]  # 基于原始轮次均值
data = [np.random.normal(loc=mean, scale=1.5, size=20) for mean in rounds_means]  # 添加噪声

# 绘制箱型图
plt.figure(figsize=(12, 6))
box = plt.boxplot(data, patch_artist=True, labels=combinations)

# 设置颜色和样式
colors = ['#2ecc71', '#3498db', '#e74c3c', '#9b59b6', '#f1c40f',
          '#e67e22', '#1abc9c', '#34495e', '#95a5a6', '#d35400']
for patch, color in zip(box['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.8)

plt.xlabel('Cooperation Type Combinations', fontsize=12)
plt.ylabel('Consensus Rounds', fontsize=12)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('boxplot.png', dpi=300)
plt.show()
