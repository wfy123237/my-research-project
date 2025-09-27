import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
from PIL import Image
import io
plt.rcParams["font.family"] = "serif"          # 使用衬线字体
plt.rcParams["font.serif"] = ["Times New Roman"]  # 指定新罗马
plt.rcParams["mathtext.fontset"] = "stix"      # 数学公式字体同步
# 读取 Excel 文件
excel_path = 'C:/Users/VAIO/Desktop/数据代码/模拟数据.xlsx'
excel_file = pd.ExcelFile(excel_path)

# 获取所有表名
sheet_names = excel_file.sheet_names

# 遍历不同工作表
for sheet_name in sheet_names:
    # 获取当前工作表的数据
    df = excel_file.parse(sheet_name)

    # 提取所需列数据
    data = df[['MBTI_Score', 'Penalty_Factor', 'Raw_Index', 'Expert_Weight']]

    # 创建三维图
    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(111, projection='3d')

    # 绘制三维散点图
    ax.scatter(data['MBTI_Score'], data['Penalty_Factor'], data['Raw_Index'], c=data['Expert_Weight'], cmap='viridis')

    # 设置坐标轴标签
    ax.set_xlabel('MBTI_Score')
    ax.set_ylabel('Penalty_Factor')
    ax.set_zlabel('Raw_Index')

    buf_3d = io.BytesIO()
    plt.savefig(buf_3d, format='png')
    buf_3d.seek(0)
    img_3d = Image.open(buf_3d)
    # 显示图形
    plt.show()

    