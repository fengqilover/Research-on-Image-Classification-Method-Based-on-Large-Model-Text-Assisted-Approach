import pandas as pd
import matplotlib.pyplot as plt

# 读取你的真实 CSV 数据
df = pd.read_csv('thesis_final_full_benchmark.csv')

# 设置中文字体（确保不报错）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 定义数据集和样式
datasets = ['DTD', 'Caltech101', 'OxfordPets', 'Food101', 'FGVCAircraft']
colors = ['#1f77b4', '#2ca02c', '#ff7f0e', '#9467bd', '#d62728']
markers = ['o', 's', '^', 'D', 'v']
models = ['qwen2.5:7b', 'llama3.2', 'gemma2:2b']

# 创建 1行3列 的子图，设置 sharey=True 共享纵坐标轴方便横向对比
fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)

for i, model_name in enumerate(models):
    ax = axes[i]
    df_model = df[df['Model'] == model_name]

    for ds, col, mark in zip(datasets, colors, markers):
        subset = df_model[df_model['Dataset'] == ds].sort_values('Alpha')
        ax.plot(subset['Alpha'], subset['Accuracy(%)'], marker=mark, label=ds, color=col, linewidth=2, markersize=6)

    ax.set_title(f'辅助模型: {model_name}', fontsize=14, fontweight='bold')
    ax.set_xlabel(r'知识融合权重 ($\alpha$)', fontsize=13)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(True, linestyle='--', alpha=0.6)

    # 仅在最左侧图显示 Y 轴标签
    if i == 0:
        ax.set_ylabel('分类准确率 Accuracy (%)', fontsize=13)

# 在最右侧图的外面添加统一图例
axes[2].legend(title='评估数据集', fontsize=12, title_fontsize=13, loc='center left', bbox_to_anchor=(1.05, 0.5))

plt.tight_layout()
plt.savefig('Figure_4_1_All_Models.png', dpi=300, bbox_inches='tight')
print("✅ 三模型完整版 图4-1 生成完毕！")