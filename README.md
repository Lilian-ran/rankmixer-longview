# RankMixer 短视频精排 · 低曝光视频长播预测

一条视频在训练期曝光不足 10 次时，自身观看反馈很少。这个项目用作者其他作品的反馈、用户近期兴趣和候选视频属性，估计该用户会不会长看，再用 RankMixer 给候选打分。

在 KuaiRand-1K 的 5,055,984 条常规曝光上训练。相对带观看反馈、简单汇总历史的 RankMixer，最终加宽版的**整体用户内 GAUC 提升 1.40–1.52 个百分点，低曝光视频用户内 GAUC 提升 1.42–1.54 个百分点**。两个离线窗口各取固定的十万条曝光，分别计算种子 42、2026 的均值。

| 离线窗口 | 整体 GAUC，基线 → 最终版 | 低曝光 GAUC，基线 → 最终版 |
|---|---|---|
| 4 月 22–29 日 | 0.716 → 0.730 | 0.720 → 0.734 |
| 4 月 30 日–5 月 8 日 | 0.716 → 0.731 | 0.718 → 0.733 |

[核心实验、归因对照与真实错例](docs/项目成果.md) · [逐种子指标与 CPU 测速](results/metrics.json) · [RankMixer 和 STCA 实现](src/rankmixer_model.py)

## 运行基线与加宽主干

下载 [KuaiRand-1K 标准数据](https://kuairand.com/)，将 CSV 解压到 data/kuairand-1k/KuaiRand-1K/data。在仓库根目录运行以下命令。

~~~sh
python -m pip install -r requirements.txt
python src/prepare_1k_comparison.py data/kuairand-1k/KuaiRand-1K/data
python src/train_1k_comparison.py runs/1k_cache runs/1k_tag_only_42 --method tag_only --seed 42 --threads 3
python src/train_1k_comparison.py runs/1k_cache runs/1k_wide_42 --method stca --split-watch-feedback --timing interest --candidate-metadata --ffn-multiplier 4 --seed 42 --threads 3
~~~

最后一条命令训练加宽主干。表中的最终分数还包含作者反馈校正和单独训练的动态加权层。[作者反馈实现](src/personal_creator_stca_1k.py) · [动态加权实现](src/dynamic_readout_1k.py) · [宽度与延迟评估](src/compare_mlp_gradients.py)
## 模型如何给一次曝光打分

以一个训练期只曝光两次的视频为例，它和其他低频视频共用 ID 向量，但仍有自己的标签、时长、上传方式、音乐类型和画幅方向。模型从三个环节得到长播分数。

1. **读取历史。** STCA 以候选视频为查询，从同一用户严格早于本次曝光的最多 16 条记录中选择相关行为。历史包含距当前的实际间隔。最近半小时内已有观看结果的记录还用于计算近期兴趣摘要。
2. **交换信息并打分。** 用户、候选、历史和页面分别映射为 16 维向量。RankMixer 交换各组的部分维度，再由四个独立的前馈网络加工。最终模型采用单层结构，每组前馈网络的维度为 16 → 64 → 16。动态加权模块根据候选和用户状态合并四组输出。
3. **利用作者历史。** 在基础分的对数几率上加入作者反馈校正。作者统计排除当前作品；低曝光候选还参考该用户此前对同作者其他作品的反应。个人样本越少，调整越小。

[数据和评估口径](docs/数据与评估.md) · [模型对照和误差分析](docs/项目成果.md) · [离线指标核验与训练参数](docs/复现.md)
