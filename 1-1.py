import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import seaborn as sns

# =============================================================================
# 全局字体设置 (保持 Arial + 大字体)
# =============================================================================
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial'] 
plt.rcParams['axes.unicode_minus'] = False 

# 加载数据
file_path = 'maternal_diet_data.xlsx'
df = pd.read_excel(file_path, engine='openpyxl')

# 分离输入和输出
X = df.iloc[:, 0:5]
y = df.iloc[:, 5:19]

# 设置特征名称
X.columns = ['蛋白质', '脂质', '碳水', '地区', '心情']
feature_names = X.columns.tolist()

print("输入数据形状:", X.shape)
print("输出数据形状:", y.shape)

# 数据标准化与模型训练准备
scaler_x = StandardScaler()
X_scaled = scaler_x.fit_transform(X)
scaler_y = StandardScaler()
y_scaled = scaler_y.fit_transform(y)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_scaled, test_size=0.2, random_state=42)

all_importances = []
for i in range(y.shape[1]):
    rf = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10, min_samples_split=5)
    rf.fit(X_train, y_train[:, i])
    all_importances.append(rf.feature_importances_)

avg_importance = np.mean(all_importances, axis=0)
importance_df = pd.DataFrame({
    '特征': feature_names,
    '重要性': avg_importance
}).sort_values('重要性', ascending=False)
importance_df['归一化重要性'] = importance_df['重要性'] / importance_df['重要性'].sum()

print("\n随机森林特征重要性:")
print(importance_df.round(4))

# =============================================================================
# 修改部分：可视化结果 (去边框 + 英文 + Arial + 大字体)
# =============================================================================

# 定义中英文映射字典
translation_map = {
    '蛋白质': 'Protein',
    '脂质': 'Lipid',
    '碳水': 'Carbohydrate',
    '地区': 'Region',
    '心情': 'Mood'
}

features_en_sorted = [translation_map[name] for name in importance_df['特征']]

# 增加画布整体尺寸
plt.figure(figsize=(14, 9))
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))

# --- 图1: 条形图 ---
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#F9A826', '#6A0DAD']
bars = ax1.bar(features_en_sorted, importance_df['归一化重要性'], color=colors)

# --- 核心修改：去掉 ax1 的边框 ---
ax1.spines['top'].set_visible(False)    # 去掉上边框
ax1.spines['right'].set_visible(False)  # 去掉右边框
ax1.spines['left'].set_visible(False)   # 去掉左边框
ax1.spines['bottom'].set_visible(False) # 去掉下边框
# ----------------------------------

# 设置标题和标签
ax1.set_title('', fontsize=24, fontweight='bold')
ax1.set_ylabel('Normalized Importance Score', fontsize=22)

# 设置刻度字体大小
ax1.tick_params(axis='x', labelsize=22, rotation=45)
ax1.tick_params(axis='y', labelsize=22)
# 保留Y轴网格线作为辅助参考
ax1.grid(True, alpha=0.3, axis='y')

# 在柱状图上添加数值标签
for bar in bars:
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height + 0.005,
             f'{height:.4f}', ha='center', va='bottom', fontsize=22)

# --- 图2: 饼图 ---
ax2.pie(importance_df['归一化重要性'], labels=features_en_sorted, autopct='%1.1f%%',
        colors=colors, startangle=90, 
        textprops={'fontsize': 22})

ax2.set_title('', fontsize=24, fontweight='bold')

plt.tight_layout()
plt.savefig('RF_Feature_Importance_Mood_NoBox.png', dpi=300, bbox_inches='tight')
plt.show()

# (中间模型评估代码保持不变)
print("\n模型性能评估:")
for i in range(y.shape[1]):
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train[:, i])
    score = rf.score(X_test, y_test[:, i])
    print(f"输出{i+1} R²分数: {score:.4f}")

# 相关性矩阵计算
corr_matrix = pd.DataFrame(X_scaled, columns=feature_names).corr()

# =============================================================================
# 热力图可视化 (保持不变：英文 + Arial + 大字体)
# =============================================================================

plt.figure(figsize=(12, 10))

feature_names_en = [translation_map[name] for name in feature_names]

# 绘制热力图
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0,
            xticklabels=feature_names_en, yticklabels=feature_names_en,
            annot_kws={"size": 16},
            cbar_kws={"label": "Correlation Coefficient"})

# 设置刻度字体
plt.xticks(fontsize=16, rotation=45)
plt.yticks(fontsize=16, rotation=0)

# 设置标题
plt.title('Feature Correlation Heatmap', fontsize=24, fontweight='bold', pad=20)

plt.tight_layout()
plt.savefig('Feature_Correlation_Heatmap_Mood_Arial.png', dpi=300, bbox_inches='tight')
plt.show()

# (后续分析代码保持不变)
print("\n心情与各电子鼻传感器的相关性分析:")
mood_correlations = []
for i in range(y.shape[1]):
    corr = np.corrcoef(X['心情'], y.iloc[:, i])[0, 1]
    mood_correlations.append((f"输出{i+1}", corr))
mood_correlations.sort(key=lambda x: abs(x[1]), reverse=True)
print("心情与电子鼻传感器的相关性 (按绝对值排序):")
for sensor, corr in mood_correlations:
    print(f"  心情 vs {sensor}: {corr:.4f}")