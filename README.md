# 中药处方推荐算法课程项目

本仓库整理了课程竞赛使用的建模、验证与导出代码。平台实测最佳提交为 `forward_guarded.csv`，F1@5 为 **0.191142874184785**。详见 [方法与结果](方法与结果.md)。

## 方法概览

利用症状和药物特征构建候选分数，结合语义特征、相似病例信号与多分支排序，并通过验证集校准最终 Top-5 推荐。`forward_export.py` 用于导出并校验最终预测。

## 运行环境

Python 3.10；依赖 NumPy、pandas、SciPy、scikit-learn、PyTorch 和 threadpoolctl。依赖列表见 `requirements.txt`。

## 数据与复现

课程提供的数据、语义特征、中间分数和最终提交 CSV 未包含在公开代码目录中。运行 `forward_export.py` 前，需将这些文件放在原脚本约定的 `data/`、`features/`、`result_lab/`、`result_optimized_v3/` 目录。各文件用途和限制参见 [原始保留包说明](README_先看这里.md)。

此仓库提供建模代码和结果记录；缺少课程数据及冻结中间结果时，不能独立生成同一份提交文件。
