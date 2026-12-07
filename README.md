# RankMixer 短视频精排

使用 KuaiRand-1K 的 505.6 万条常规曝光预测长播，重点评估训练期曝光少于 10 次的视频。以带观看反馈、简单汇总最近 16 条历史的 RankMixer 为基线，最终版在两个离线窗口的整体用户内 GAUC 提高 1.40–1.52 个百分点，低曝光视频用户内 GAUC 提高 1.42–1.54 个百分点。

## 项目导航

| 想了解什么 | 从这里开始 |
|---|---|
| 哪些改动有效，解决了什么问题 | [项目成果与真实错例](docs/项目成果.md) |
| 模型怎么实现、怎么训练 | [RankMixer 与 STCA](src/rankmixer_model.py) · [训练入口](src/train_1k_comparison.py) |
| 指标如何比较，原始数字在哪 | [基线对照](results/project_baselines.json) · [加宽与加深对照](results/1k_depth_review) |

## 方法与结果

- 针对低曝光视频，引入作者其他作品的长播反馈，以及用户过去对该作者的个人反馈。训练期最后三天，扩大历史范围后，可利用个人作者反馈的低曝光记录比例从 0.34% 提高到 39.4%。
- STCA 根据当前候选读取历史，结合时间间隔与最近半小时的反馈。候选视频属性帮助区分训练期行为较少的作品。
- 在 RankMixer 输出端动态合并四组分数，将主干四个 FFN 加宽至 64 个隐藏单元。与第五版相比，加宽额外带来 0.07–0.12 个百分点的整体用户内 GAUC 提升。

训练使用 2022 年 4 月 8–21 日的日志。4 月 22–29 日与 4 月 30 日–5 月 8 日各固定抽取十万条曝光，报告两个种子的均值。两段数据均用于离线复核。

[六项改进、消融与真实错例](docs/项目成果.md) · [逐步实验记录](docs/实验记录.md) · [MLP 基线与梯度复查](docs/MLP对照与梯度复查.md)

## 运行基础实验

使用 Python、CPU 版 PyTorch 和 requirements.txt 中的依赖。从 [KuaiRand 官方网站](https://kuairand.com/) 获取 KuaiRand-1K，将解压后的 CSV 文件放入下列命令指定的 data 目录。在仓库根目录运行：

~~~sh
python -m pip install -r requirements.txt
python src/prepare_1k_comparison.py data/kuairand-1k/KuaiRand-1K/data --output runs/local_cache
python src/train_1k_comparison.py runs/local_cache runs/local_baseline --method tag_only --seed 42 --threads 3
~~~

以上命令训练带观看反馈、简单汇总历史的基线。各阶段的训练与评估入口见实验记录。[results](results) 目录提供实验指标、训练摘要与梯度记录。原始数据、模型权重和预测缓存需要在本地准备。
