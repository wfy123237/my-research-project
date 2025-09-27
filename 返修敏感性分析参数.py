import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from scipy.special import expit
from tqdm import tqdm

# ================== 配置 ==================
N_AGENTS = 100
ITER_MAX = 50
N_RUNS = 20  # 每组参数重复次数

# 参数范围
penalty_values = [ 0.05, 0.1, 0.2, 0.3, 0.35]
k_values = [0.1, 0.5, 1, 2, 5]
gamma_values = [0.6, 0.7, 0.8, 0.9, 0.95]
cutoffs_values = [2, 3, 4, 5]

# ================== 工具函数 ==================
def mbti_to_index(mbti: str, expert_weight: float, penalty: float, eps=1e-6) -> float:
    """MBTI -> 合作意愿指数 (raw)，避免 log(0) 和除零"""
    weights = {"EI":0.2,"SN":0.3,"TF":0.4,"JP":0.1}
    d_EI = 1 if mbti[0]=="E" else 0
    d_SN = 1 if mbti[1]=="N" else 0
    d_TF = 1 if mbti[2]=="F" else 0
    d_JP = 1 if mbti[3]=="J" else 0
    mbti_score = (weights["EI"]*d_EI + weights["SN"]*d_SN +
                  weights["TF"]*d_TF + weights["JP"]*d_JP)

    expert_weight = max(expert_weight, eps)   # 避免除 0
    val = (mbti_score / expert_weight) * penalty
    val = max(val, eps)  # 避免 log(0) 或负数
    return np.log(val)

def normalize_index(raw_scores, k=1.0):
    """Sigmoid 归一化，安全处理 NaN/inf"""
    raw_scores = np.nan_to_num(raw_scores, nan=0.0, posinf=10, neginf=-10)
    mu = np.mean(raw_scores)
    return expit(k * (raw_scores - mu))


def simulate_consensus(initial_scores, G, gamma=0.8, eta=0.2):
    """迭代共识模型"""
    scores = initial_scores.copy()
    cost = 0.0
    for t in range(ITER_MAX):
        new_scores = scores.copy()
        for i in G.nodes():
            neighbors = list(G.neighbors(i))
            if neighbors:
                avg_neighbor = np.mean([scores[j] for j in neighbors])
                delta = eta * (avg_neighbor - scores[i])
                new_scores[i] += delta
                cost += abs(delta)
        scores = new_scores
        acl = 1 - np.std(scores)
        if acl >= gamma:
            return t+1, acl, cost/len(scores)
    return ITER_MAX, acl, cost/len(scores)

# ================== 敏感性实验 ==================
def run_sensitivity():
    results = []
    mbti_types = ["ENTJ","ENFJ","INTJ","INFJ","ESTJ","ISTJ","ENTP","INTP",
                  "ENFP","INFP","ESFJ","ISFJ","ESTP","ISTP","ESFP","ISFP"]

    for penalty in penalty_values:
        for k in k_values:
            for gamma in gamma_values:
                for cutoffs in cutoffs_values:
                    metrics = []
                    for run in range(N_RUNS):
                        # 随机生成代理 MBTI & 权重
                        mbti_list = np.random.choice(mbti_types, N_AGENTS)
                        weights_expert = np.random.rand(N_AGENTS)
                        weights_expert /= weights_expert.sum()

                        raw_scores = [mbti_to_index(m, w, penalty)
                                      for m, w in zip(mbti_list, weights_expert)]
                        norm_scores = normalize_index(np.array(raw_scores), k=k)

                        # 网络 & 共识模拟
                        G = nx.erdos_renyi_graph(N_AGENTS, 0.2, seed=run)
                        steps, acl, cost = simulate_consensus(norm_scores, G, gamma=gamma)

                        metrics.append((steps, acl, cost))

                    arr = np.array(metrics)
                    results.append({
                        "penalty": penalty, "k": k, "gamma": gamma, "cutoffs": cutoffs,
                        "Steps_mean": arr[:,0].mean(),
                        "ACL_mean": arr[:,1].mean(),
                        "Cost_mean": arr[:,2].mean()
                    })
    return pd.DataFrame(results)

# ================== 主程序 ==================
if __name__ == "__main__":
    df = run_sensitivity()
    df.to_csv("mbti_sensitivity_results.csv", index=False)
    print("敏感性实验完成，结果保存为 mbti_sensitivity_results.csv")
    print(df.head())

    # -------- 单因子敏感性示例：ACL vs penalty --------
    pivot_penalty = df.groupby("penalty")["ACL_mean"].mean()
    plt.plot(pivot_penalty.index, pivot_penalty.values, marker="o")
    plt.xlabel("Penalty")
    plt.ylabel("ACL (mean)")
    plt.title("Sensitivity of ACL to Penalty")
    plt.savefig("sensitivity_penalty_acl.png", dpi=300)
    plt.show()

    # -------- 双因子交互示例：Penalty × k 对 ACL --------
    heatmap_data = df.pivot_table(index="penalty", columns="k", values="ACL_mean")
    plt.imshow(heatmap_data, cmap="viridis", aspect="auto", origin="lower")
    plt.colorbar(label="ACL_mean")
    plt.xticks(range(len(heatmap_data.columns)), heatmap_data.columns)
    plt.yticks(range(len(heatmap_data.index)), heatmap_data.index)
    plt.xlabel("k (Sigmoid coefficient)")
    plt.ylabel("Penalty")
    plt.title("ACL sensitivity (Penalty × k)")
    plt.savefig("sensitivity_penalty_k_acl.png", dpi=300)
    plt.show()
    # -------- 单因子敏感性：ACL vs k --------
    pivot_k = df.groupby("k")["ACL_mean"].mean()
    plt.plot(pivot_k.index, pivot_k.values, marker="o")
    plt.xlabel("k (Sigmoid coefficient)")
    plt.ylabel("ACL (mean)")
    plt.title("Sensitivity of ACL to k")
    plt.savefig("sensitivity_k_acl.png", dpi=300)
    plt.show()
