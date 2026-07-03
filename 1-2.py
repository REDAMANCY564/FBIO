import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score, ConfusionMatrixDisplay
import seaborn as sns
import os

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# 加载你的Excel文件
file_path ='electronic_nose_data.xlsx'
df = pd.read_excel(file_path)

# 查看数据结构
print("数据形状:", df.shape)
print("前几行数据:")
print(df.head())
print("标签分布:")
print(df.iloc[:, 0].value_counts())

# 确保每个类别有足够的样本
category_counts = df.iloc[:, 0].value_counts()
print("每个类别的样本数:")
print(category_counts)

# 提取特征和标签
X = df.iloc[:, 1:15]  # 第二到第十五列为特征
y = df.iloc[:, 0]     # 第一列为标签

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# 保存测试集的原始索引，方便后续查找
test_indices = X_test.index

# 标准化特征
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 应用PCA进行降维
pca = PCA(n_components=0.95)  # 保留95%的方差
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

print(f"原始特征数: {X.shape[1]}")
print(f"PCA降维后特征数: {X_train_pca.shape[1]}")

# 定义参数网格用于网格搜索
param_grid = {
    'C': [0.1, 1, 10, 100],
    'gamma': [1, 0.1, 0.01, 0.001],
    'kernel': ['rbf', 'linear']
}

# 创建GridSearchCV对象
grid = GridSearchCV(
    SVC(probability=True), 
    param_grid, 
    refit=True, 
    verbose=1,  # 降低详细程度
    cv=5,
    n_jobs=-1  # 使用所有可用的CPU核心
)

# 训练模型
print("开始训练模型...")
grid.fit(X_train_pca, y_train)

# 输出最佳参数
print("最佳参数:", grid.best_params_)

# 使用最佳模型进行预测
y_pred = grid.predict(X_test_pca)

# 评估模型
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

print(f"准确率: {accuracy:.4f}")
print("分类报告:")
print(report)

# 绘制混淆矩阵
fig, ax = plt.subplots(figsize=(10, 8))
disp = ConfusionMatrixDisplay.from_estimator(
    grid, X_test_pca, y_test, 
    ax=ax, 
    cmap=plt.cm.Blues,
    display_labels=grid.classes_
)
disp.ax_.set_title("混淆矩阵", fontsize=16)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("混淆矩阵.png", dpi=300, bbox_inches='tight')
plt.show()

# 绘制PCA降维后的数据分布（前两个主成分）
if X_train_pca.shape[1] >= 2:
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(
        X_train_pca[:, 0], X_train_pca[:, 1], 
        c=pd.factorize(y_train)[0], 
        cmap='viridis', 
        alpha=0.7
    )
    plt.colorbar(scatter, label='类别')
    plt.xlabel('第一主成分')
    plt.ylabel('第二主成分')
    plt.title('PCA降维后的数据分布')
    plt.savefig("PCA数据分布.png", dpi=300, bbox_inches='tight')
    plt.show()

# 绘制特征重要性（基于PCA）
if hasattr(pca, 'components_'):
    plt.figure(figsize=(12, 6))
    feature_importance = np.abs(pca.components_[0])
    feature_names = X.columns
    indices = np.argsort(feature_importance)[::-1]
    
    plt.bar(range(len(feature_importance)), feature_importance[indices])
    plt.xticks(range(len(feature_importance)), [feature_names[i] for i in indices], rotation=45)
    plt.xlabel('特征')
    plt.ylabel('重要性（第一主成分的绝对值）')
    plt.title('特征重要性（基于PCA）')
    plt.tight_layout()
    plt.savefig("特征重要性.png", dpi=300, bbox_inches='tight')
    plt.show()

# 绘制准确率变化曲线（网格搜索过程）
def plot_grid_search_results(grid):
    results = pd.DataFrame(grid.cv_results_)
    
    # 筛选出最佳核函数的结果
    best_kernel = grid.best_params_['kernel']
    results = results[results['param_kernel'] == best_kernel]
    
    # 提取C和gamma参数
    c_values = sorted(results['param_C'].unique())
    gamma_values = sorted(results['param_gamma'].unique())
    
    # 创建热力图
    mean_scores = results['mean_test_score'].values
    mean_scores = mean_scores.reshape(len(c_values), len(gamma_values))
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(mean_scores, 
                xticklabels=gamma_values, 
                yticklabels=c_values,
                annot=True, fmt=".3f", cmap="viridis")
    plt.xlabel('Gamma')
    plt.ylabel('C')
    plt.title('网格搜索准确率热力图')
    plt.savefig("网格搜索热力图.png", dpi=300, bbox_inches='tight')
    plt.show()

plot_grid_search_results(grid)

# 保存模型评估结果到文件
with open("模型评估结果.txt", "w", encoding="utf-8") as f:
    f.write(f"最佳参数: {grid.best_params_}\n")
    f.write(f"准确率: {accuracy:.4f}\n")
    f.write("分类报告:\n")
    f.write(report)
    f.write(f"\nPCA降维后保留的特征数: {X_train_pca.shape[1]}\n")
    f.write(f"训练样本数: {len(X_train)}\n")
    f.write(f"测试样本数: {len(X_test)}\n")

# 新增功能：查询特定组别的分类详情
def analyze_classification_results(y_true, y_pred, indices, class_name):
    """
    分析特定类别的分类结果
    
    参数:
    y_true: 真实标签
    y_pred: 预测标签
    indices: 测试样本的原始索引
    class_name: 要查询的类别名称
    """
    # 获取属于该类别的样本索引
    class_indices = y_true[y_true == class_name].index
    
    if len(class_indices) == 0:
        print(f"测试集中没有类别 '{class_name}' 的样本")
        return
    
    # 获取这些样本在测试集中的位置
    test_positions = [i for i, idx in enumerate(indices) if idx in class_indices]
    
    # 分离正确和错误分类的样本
    correct = []
    incorrect = []
    
    for pos in test_positions:
        original_idx = indices[pos]
        if y_pred[pos] == y_true[original_idx]:
            correct.append(original_idx)
        else:
            incorrect.append(original_idx)
    
    # 输出结果
    print(f"\n=== 类别 '{class_name}' 的分类结果 ===")
    print(f"测试集中该类样本总数: {len(class_indices)}")
    print(f"正确分类的样本数: {len(correct)}")
    print(f"错误分类的样本数: {len(incorrect)}")
    
    if correct:
        print("\n正确分类的样本 (Excel行号):")
        excel_rows_correct = [idx + 2 for idx in correct]  # 转换为Excel行号
        print(excel_rows_correct)

    else:
        print("\n没有正确分类的样本")
    
    if incorrect:
        print("\n错误分类的样本 (Excel行号):")
        excel_rows_incorrect = [idx + 2 for idx in incorrect]  # 转换为Excel行号
        print(excel_rows_incorrect)

        
        # 显示错误分类的详细信息
        print("\n错误分类详情:")
        for idx in incorrect:
            actual_pos = list(indices).index(idx)
            print(f"样本Excel行号 {idx+2}: 实际类别 '{y_true[idx]}', 预测为 '{y_pred[actual_pos]}'")
    else:
        print("\n所有样本都正确分类")
    
    return correct, incorrect

# 提供交互式查询功能
print("\n=== 分类详情查询 ===")
print("可用类别:", list(y.unique()))

while True:
    class_to_check = input("\n请输入要查询的类别名称(输入'exit'退出): ")
    
    if class_to_check.lower() == 'exit':
        break
        
    if class_to_check not in y.unique():
        print(f"错误: 类别 '{class_to_check}' 不存在。可用类别: {list(y.unique())}")
        continue
        
    correct, incorrect = analyze_classification_results(y, y_pred, test_indices, class_to_check)
    if correct is None and incorrect is None:
       continue
    # 保存结果到文件
    with open(f"类别_{class_to_check}_分类详情.txt", "w", encoding="utf-8") as f:
        f.write(f"类别 '{class_to_check}' 的分类详情\n")
        f.write(f"测试集中该类样本总数: {len(correct) + len(incorrect)}\n")
        f.write(f"正确分类的样本数: {len(correct)}\n")
        f.write(f"错误分类的样本数: {len(incorrect)}\n")
        
        if correct:
           f.write("\n\n错误分类的样本 (Excel行号):\n")
           excel_rows_incorrect = [idx + 2 for idx in incorrect]  # 转换为Excel行号
           f.write(", ".join(map(str, excel_rows_incorrect)))

        else:
            f.write("\n没有正确分类的样本")
        
        if incorrect:
            f.write("\n\n错误分类的样本 (Excel行号):\n")
            excel_rows_incorrect = [idx + 2 for idx in incorrect]  # 转换为Excel行号
            f.write(", ".join(map(str, excel_rows_incorrect)))
            f.write("\n\n错误分类详情:\n")
            for idx in incorrect:
                actual_pos = list(test_indices).index(idx)
                f.write(f"样本Excel行号 {idx+2}: 实际类别 '{y[idx]}', 预测为 '{y_pred[actual_pos]}'\n")

        else:
            f.write("\n所有样本都正确分类")
    
    print(f"结果已保存到文件: 类别_{class_to_check}_分类详情.txt")

print("所有图表和结果已保存到当前目录")