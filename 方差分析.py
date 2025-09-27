import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.formula.api import ols
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.stats.multicomp import pairwise_tukeyhsd

plt.rcParams["font.family"] = "serif"          # 使用衬线字体
plt.rcParams["font.serif"] = ["Times New Roman"]  # 指定新罗马
plt.rcParams["mathtext.fontset"] = "stix"      # 数学公式字体同步
# 读取 Excel 文件
excel_path = 'C:/Users/VAIO/Desktop/数据代码/模拟数据.xlsx'
excel_file = pd.ExcelFile(excel_path)

# 获取所有表名
sheet_names = excel_file.sheet_names

# 定义要进行方差分析的数值变量
numeric_vars = ['MBTI_Score', 'Penalty_Factor', 'Expert_Weight', 'Raw_Index']

# 遍历不同工作表
for sheet_name in sheet_names:
    print(f"正在处理工作表: {sheet_name}")
    # 获取当前工作表的数据
    df = excel_file.parse(sheet_name)

    # 检查所需列是否存在
    required_columns = numeric_vars + ['MBTI_Type']
    for col in required_columns:
        if col not in df.columns:
            print(f"工作表 {sheet_name} 中缺少列 {col}，跳过该工作表。")
            break
    else:
        # 进行方差分析
        for var in numeric_vars:
            try:
                # 构建方差分析模型
                model = ols(f'{var} ~ C(MBTI_Type)', data=df).fit()
                anova_table = sm.stats.anova_lm(model, typ=2)
                print(f'方差分析结果：{var}')
                print(anova_table)

                # 绘制箱线图来直观展示不同 MBTI_Type 下各数值变量的分布
                plt.figure(figsize=(10, 6))
                sns.boxplot(x='MBTI_Type', y=var, data=df)

                plt.show()

                # 进行事后检验（这里以 Tukey HSD 检验为例）
                tukey = pairwise_tukeyhsd(endog=df[var], groups=df['MBTI_Type'], alpha=0.05)
                print(f'Tukey HSD 检验结果：{var}')
                print(tukey)
            except Exception as e:
                print(f'分析 {var} 时出现错误：{e}')
