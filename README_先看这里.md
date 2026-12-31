# 最佳结果保留包

这是平台最好提交 `forward_guarded.csv` 的独立保留包。平台实测 F1@5 为 0.191142874184785。保留包仅复制原文件，没有删除或移动项目中的文件。

## 最重要的文件

- `result_forward/offline_only/forward_guarded.csv`：实际最好提交文件，6,753 行。SHA-256：`848a7e19e31e4bfe543355f7ebbc88f7c18e870a7b26a5e4e0531fc5ea81147f`。
- `forward_export.py`：从包内数据、V3 分数和历史校准缓存重新导出并核对提交文件。
- `result_forward/复盘.md`：方法、验证、平台成绩与局限。
- `文件清单.json`：各保留文件的大小和 SHA-256。

## 复现命令

在本文件夹中运行：

```powershell
D:/anaconda/python.exe forward_export.py
```

脚本若发现已有 CSV，会逐行检查重新计算的预测与文件一致，然后进行格式校验。它使用 `data/` 下的原始竞赛数据、`features/` 下的冻结语义向量、`result_optimized_v3/test_scores_v3.npz` 中已保存的 V3 测试分数，以及 `result_lab/router_cache_*.npz` 中的历史排序缓存。包内同时保存了这些数据的生成与建模代码依赖。重训 V3 需要原有 Python 环境中的 PyTorch、NumPy、pandas、SciPy、scikit-learn 和 threadpoolctl。

`result_optimized_v3/test_scores_v3.npz` 和路由缓存是已计算的中间结果；本包能复现最终 CSV，但若要从零重跑全部模型训练及所有探索实验，仍需更多历史实验输出、计算资源和环境配置。请先保留项目原目录备份，再决定是否清理。
