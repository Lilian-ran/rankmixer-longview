# 实验结果索引

| 问题 | 结果 |
|---|---|
| 基础 MLP、RankMixer、观看反馈与 STCA 分别表现如何 | [两时段逐种子指标](project_baselines.json) |
| 个人作者反馈覆盖了多少低曝光视频 | [训练期诊断](1k_personal_creator_diagnostic.json) |
| 时间间隔和近期兴趣有多少贡献 | [STCA 消融](1k_recent_interest) |
| 候选视频是否应该参与分配权重 | [等参数对照](1k_context_readout) |
| 主干加宽和加深哪个更合适 | [排序、区间和 CPU 成本](1k_depth_review) |

文件名中的 validation 和 later 分别对应 4 月 22–29 日、4 月 30 日–5 月 8 日，42 与 2026 为训练种子。指标定义、基线及各阶段的实验解释见[项目成果](../docs/项目成果.md)。
