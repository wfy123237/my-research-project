import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from scipy.special import expit
import warnings

warnings.filterwarnings('ignore')

# ============ 配置 ============
INPUT_FILE = "agents_personality.csv"
N_AGENTS = 100
ITER_MAX = 100
GAMMA = 0.8
N_RUNS = 50

NETWORK_TYPES = {
    "Random": {"p": 0.2},
    "Small World": {"k": 4, "p": 0.3},
    "Scale Free": {"m": 2}
}


# ============ 工具函数 ============
def mbti_to_index(row, weights=None):
    """计算 MBTI 合作意愿指数"""
    if weights is None:
        weights = {"EI": 0.2, "SN": 0.3, "TF": 0.4, "JP": 0.1}
    d_EI = 1 if row["MBTI"][0] == "E" else 0
    d_SN = 1 if row["MBTI"][1] == "N" else 0
    d_TF = 1 if row["MBTI"][2] == "F" else 0
    d_JP = 1 if row["MBTI"][3] == "J" else 0
    mbti_score = (weights["EI"] * d_EI + weights["SN"] * d_SN +
                  weights["TF"] * d_TF + weights["JP"] * d_JP)
    if row["MBTI"] in ['INTJ', 'ISTJ', 'ESFJ']:
        penalty = 0.3
    elif row["MBTI"] in ['ENTJ', 'ESTJ', 'ISFJ', 'ENFJ', 'ISTP', 'ISFP']:
        penalty = 0.2
    else:
        penalty = 0.1
    expert_weight = row.get("Expert_Weight", np.random.rand())
    raw_index = np.log(max((mbti_score / max(expert_weight, 1e-6)) * penalty, 1e-10))
    return raw_index


def normalize_index(raw_indices, k=1.0):
    """Sigmoid 归一化"""
    mu = np.mean(raw_indices)
    return expit(k * (raw_indices - mu))


def create_network(network_type, n_agents, seed, params):
    """生成不同类型网络"""
    if network_type == "Random":
        return nx.erdos_renyi_graph(n_agents, params["p"], seed=seed)
    elif network_type == "Small World":
        return nx.watts_strogatz_graph(n_agents, params["k"], params["p"], seed=seed)
    elif network_type == "Scale Free":
        return nx.barabasi_albert_graph(n_agents, params["m"], seed=seed)
    else:
        raise ValueError(f"未知网络类型: {network_type}")


def simulate_consensus(initial_scores, G, eta=0.2):
    """共识模拟，返回收敛性和稳定性指标"""
    n_agents = len(initial_scores)
    scores = initial_scores.copy()
    cost = 0.0
    convergence_time = ITER_MAX
    final_acl = 0

    for t in range(ITER_MAX):
        new_scores = scores.copy()
        step_cost = 0.0
        for i in G.nodes():
            neighbors = list(G.neighbors(i))
            if neighbors:
                avg_neighbor = np.mean([scores[j] for j in neighbors])
                delta = eta * (avg_neighbor - scores[i])
                new_scores[i] += delta
                step_cost += abs(delta)
        scores = new_scores
        cost += step_cost
        acl = 1 - np.std(scores)
        if acl >= GAMMA and convergence_time == ITER_MAX:
            convergence_time = t + 1
            final_acl = acl
    if convergence_time == ITER_MAX:
        final_acl = 1 - np.std(scores)
    return {
        "convergence_time": convergence_time,
        "final_acl": final_acl,
        "total_cost": cost / n_agents,
        "convergence_success": 1 if convergence_time < ITER_MAX else 0
    }


# ============ 主流程 ============
def main():
    df = pd.read_csv(INPUT_FILE)
    if "Expert_Weight" not in df.columns:
        df["Expert_Weight"] = np.random.rand(len(df))
        df["Expert_Weight"] /= df["Expert_Weight"].sum()
    df["Raw_MB"] = df.apply(mbti_to_index, axis=1)
    df["MBTI_Score"] = normalize_index(df["Raw_MB"].values)

    stability_results = []
    for net_name, net_params in NETWORK_TYPES.items():
        print(f"模拟 {net_name} 网络...")
        results = []
        for run in range(N_RUNS):
            G = create_network(net_name, N_AGENTS, run, net_params)
            mbti_init = df["MBTI_Score"].sample(N_AGENTS, random_state=run).to_numpy()
            result = simulate_consensus(mbti_init, G)
            results.append(result)
        stability_results.append({
            "network_type": net_name,
            "convergence_time_mean": np.mean([r["convergence_time"] for r in results]),
            "final_acl_mean": np.mean([r["final_acl"] for r in results]),
            "cost_mean": np.mean([r["total_cost"] for r in results]),
            "success_rate": np.mean([r["convergence_success"] for r in results])
        })

    stability_df = pd.DataFrame(stability_results)
    stability_df.to_csv("mbti_convergence_stability_summary.csv", index=False)
    print(stability_df)

    # 可视化
    plt.figure(figsize=(12, 6))
    metrics = ["convergence_time_mean", "final_acl_mean", "cost_mean", "success_rate"]
    for i, metric in enumerate(metrics, 1):
        plt.subplot(2, 2, i)
        plt.bar(stability_df["network_type"], stability_df[metric], color="skyblue", edgecolor="k")
        plt.title(metric)
    plt.tight_layout()
    plt.savefig("mbti_convergence_stability_summary.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    main()
