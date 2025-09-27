import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from sklearn.metrics import adjusted_rand_score
from scipy.stats import ttest_rel, wilcoxon
from scipy.special import expit  # sigmoid

# ============ 配置 ============
INPUT_FILE = "agents_personality.csv"  # 需要包含 MBTI, Openness, Conscientiousness, Extraversion, Agreeableness, Neuroticism
N_AGENTS = 100
ITER_MAX = 50
GAMMA = 0.8  # 共识阈值
N_RUNS = 50  # 重复次数


# ============ 工具函数 ============
def mbti_to_index(row, weights=None):
    """根据原文公式计算 MBTI 合作意愿指数"""
    if weights is None:
        weights = {"EI": 0.2, "SN": 0.3, "TF": 0.4, "JP": 0.1}

    # 四个维度打分
    d_EI = 1 if row["MBTI"][0] == "E" else 0
    d_SN = 1 if row["MBTI"][1] == "N" else 0
    d_TF = 1 if row["MBTI"][2] == "F" else 0
    d_JP = 1 if row["MBTI"][3] == "J" else 0
    mbti_score = (weights["EI"] * d_EI + weights["SN"] * d_SN +
                  weights["TF"] * d_TF + weights["JP"] * d_JP)

    # penalty 系数（MBTI 分组规则）
    if row["MBTI"] in ['INTJ', 'ISTJ', 'ESFJ']:
        penalty = 0.3
    elif row["MBTI"] in ['ENTJ', 'ESTJ', 'ISFJ', 'ENFJ', 'ISTP', 'ISFP']:
        penalty = 0.2
    else:
        penalty = 0.1

    expert_weight = row.get("Expert_Weight", np.random.rand())

    # 添加保护，避免除零或对数计算错误
    if mbti_score <= 0 or expert_weight <= 0:
        raw_index = np.log(1e-10)  # 很小的值
    else:
        raw_index = np.log((mbti_score / expert_weight) * penalty)

    return raw_index


def assign_bigfive_penalty(row):
    """根据 Big-Five 特征动态分配 penalty"""
    O, C, E, A, N = row["Openness"], row["Conscientiousness"], row["Extraversion"], row["Agreeableness"], row[
        "Neuroticism"]
    if C > 0.6 and A > 0.6 and N < 0.4:
        return 0.3
    elif (O > 0.5 or E > 0.5) and N < 0.6:
        return 0.2
    else:
        return 0.1


def bigfive_to_index(row, weights=None):
    """Big-Five 合作意愿指数"""
    if weights is None:
        weights = {"O": 0.15, "C": 0.25, "E": 0.15, "A": 0.25, "N": 0.20}
    big5_score = (weights["O"] * row["Openness"] +
                  weights["C"] * row["Conscientiousness"] +
                  weights["E"] * row["Extraversion"] +
                  weights["A"] * row["Agreeableness"] -
                  weights["N"] * row["Neuroticism"])
    penalty = assign_bigfive_penalty(row)
    expert_weight = row.get("Expert_Weight", np.random.rand())

    # 添加保护，避免除零或对数计算错误
    if big5_score <= 0 or expert_weight <= 0:
        raw_index = np.log(1e-10)  # 很小的值
    else:
        raw_index = np.log((big5_score / expert_weight) * penalty)

    return raw_index


def normalize_index(raw_indices, k=1.0):
    mu = np.mean(raw_indices)
    return expit(k * (raw_indices - mu))


def safe_binning(values, n_bins=3):
    """稳健分箱，避免重复边界和 NaN"""
    s = pd.Series(values)

    # 检查是否所有值都是 NaN
    if s.isna().all():
        # 返回与输入长度相同的 NaN 数组
        return np.full(len(s), np.nan)

    s = s.dropna()

    # 检查非 NaN 值的数量是否足够分箱
    if len(s) == 0:
        return np.full(len(values), np.nan)

    if s.nunique() < n_bins:
        try:
            return pd.cut(s, bins=n_bins, labels=False, duplicates="drop").values
        except ValueError:
            # 如果分箱失败，返回基于排序的简单分箱
            return pd.Series(pd.factorize(s)[0]).values
    else:
        try:
            return pd.qcut(s, q=n_bins, labels=False, duplicates="drop").values
        except ValueError:
            # 如果分位数分箱失败，尝试等宽分箱
            return pd.cut(s, bins=n_bins, labels=False, duplicates="drop").values


def simulate_consensus(initial_scores, G, eta=0.2):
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
        if acl >= GAMMA:
            return t + 1, acl, cost / len(scores)
    return ITER_MAX, acl, cost / len(scores)


# ============ 主流程 ============
def main():
    df = pd.read_csv(INPUT_FILE)
    if "Expert_Weight" not in df.columns:
        df["Expert_Weight"] = np.random.rand(len(df))
        df["Expert_Weight"] /= df["Expert_Weight"].sum()

    # 计算 Raw 指数
    df["Raw_MB"] = df.apply(mbti_to_index, axis=1)
    df["Raw_B5"] = df.apply(bigfive_to_index, axis=1)

    # Sigmoid 归一化
    df["MBTI_Score"] = normalize_index(df["Raw_MB"].values)
    df["Big5_Score"] = normalize_index(df["Raw_B5"].values)

    results = []
    for run in range(N_RUNS):
        G = nx.erdos_renyi_graph(N_AGENTS, 0.2, seed=run)

        mbti_init = df["MBTI_Score"].sample(N_AGENTS, random_state=run).to_numpy()
        steps_mb, acl_mb, cost_mb = simulate_consensus(mbti_init, G)

        big5_init = df["Big5_Score"].sample(N_AGENTS, random_state=run).to_numpy()
        steps_b5, acl_b5, cost_b5 = simulate_consensus(big5_init, G)

        mbti_labels = safe_binning(mbti_init, n_bins=3)
        big5_labels = safe_binning(big5_init, n_bins=3)

        # 处理 NaN 值后再计算 ARI
        valid_indices = ~np.isnan(mbti_labels) & ~np.isnan(big5_labels)
        if np.any(valid_indices):
            ari = adjusted_rand_score(mbti_labels[valid_indices], big5_labels[valid_indices])
        else:
            ari = 0  # 或 np.nan，根据您的需求

        results.append([steps_mb, acl_mb, cost_mb,
                        steps_b5, acl_b5, cost_b5, ari])

    res_df = pd.DataFrame(results, columns=[
        "Steps_MB", "ACL_MB", "Cost_MB",
        "Steps_B5", "ACL_B5", "Cost_B5", "ARI"
    ])
    print("平均结果：\n", res_df.mean())

    # 统计检验
    print("\n统计检验：")

    def report_stat(name, x, y, use_ttest=False):
        diff = x - y
        if np.all(diff == 0):
            print(f"{name}: 差异=0, p=1.0, CI=[0,0]")
        else:
            if use_ttest:
                stat, p = ttest_rel(x, y)
                mean_diff = np.mean(diff)
                ci_low, ci_high = np.percentile(diff, [2.5, 97.5])
                print(
                    f"{name}: t-test stat={stat:.3f}, p={p:.4f}, mean_diff={mean_diff:.4f}, CI=[{ci_low:.4f},{ci_high:.4f}]")
            else:
                stat, p = wilcoxon(x, y)
                mean_diff = np.mean(diff)
                ci_low, ci_high = np.percentile(diff, [2.5, 97.5])
                print(
                    f"{name}: Wilcoxon stat={stat:.3f}, p={p:.4f}, mean_diff={mean_diff:.4f}, CI=[{ci_low:.4f},{ci_high:.4f}]")

    report_stat("Steps", res_df["Steps_MB"], res_df["Steps_B5"])
    report_stat("Cost", res_df["Cost_MB"], res_df["Cost_B5"])
    report_stat("ACL", res_df["ACL_MB"], res_df["ACL_B5"], use_ttest=True)

    # 保存结果
    res_df.to_csv("mbti_big5_index_comparison.csv", index=False)

    # 绘图
    plt.figure(figsize=(6, 4))
    plt.hist(res_df["ARI"], bins=10, alpha=0.7, edgecolor='k', label="ARI MBTI vs Big-Five")
    plt.xlabel("ARI")
    plt.ylabel("Frequency")
    plt.title("Classification Consistency")
    plt.legend()
    plt.savefig("ari_distribution.png", dpi=300)
    plt.show()

    # ACL/Cost 对比条形图
    summary = res_df[["ACL_MB", "ACL_B5", "Cost_MB", "Cost_B5"]].mean()
    df_plot = pd.DataFrame({
        "Metric": ["ACL", "Cost"],
        "MBTI": [summary["ACL_MB"], summary["Cost_MB"]],
        "BigFive": [summary["ACL_B5"], summary["Cost_B5"]]
    }).set_index("Metric")

    df_plot.plot(kind="bar", figsize=(6, 4), edgecolor="k")
    plt.ylabel("Value")
    plt.title("Comparison of ACL and Cost (MBTI vs Big-Five)")
    plt.tight_layout()
    plt.savefig("acl_cost_comparison.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    main()