# SmolVLA 与 π0.5 40k 闭环评估记录

整理日期：2026-12-01（Asia/Shanghai）。

范围：原始200条Newton数据，按episode划分为140条训练、20条验证、40条测试；两模型均使用40,000步checkpoint。本文统计已完成且通过轨迹、动作和视频校验的场景。

当前有效结果：SmolVLA 39/40条，Scene79按用户要求未补跑，不计入分母；π0.5 40/40条，已于2026-11-30约13:30完成。SmolVLA当前有效集与π0.5完整测试集相差Scene79，下面另外给出共同39场景的配对统计。

## 1. 评估协议与统计口径

| 项目 | 配置 |
|---|---|
| 输入 | 三路RGB，各取t−0.6、t−0.3、t，共9张图；三个时刻的28维状态；任务文本 |
| 输出 | 四关节速度命令：swing、boom、stick、bucket |
| 动作频率 | 仿真时间10 Hz，每步0.1秒 |
| 预测与执行 | 一次预测10步，执行3步后重新推理 |
| episode终止 | 完成10次物理挖掘／运输／开斗／返回循环即结束；否则累计5000步封顶；无单轮500步超时 |
| 单轮达标 | 已完成物理返回；新送入车斗的源物料≥50 kg；通过该场景的观测挖取量检查 |
| 整条达标 | 10轮全部合格；最终车斗新物料≥400 kg；最终留存量／累计送入量≥80%；模型动作审计通过 |
| 铲斗残料限制 | **已取消**，返回时铲斗仍有残料不再作为失败原因 |
| 评分版本 | `physical_return_mass_no_empty_bucket_v1` |

“前5轮全部达标”取每条10轮rollout的前5轮，未完成前5轮的episode计为失败。此指标未额外重算第5轮时刻的整条留存门槛。“至少8轮达标”统计episode内合格轮数≥8，无需这8轮相邻。

单轮达标率默认以实际完成轮数为分母；未完成轮次不归入0 kg。物料质量按源物料ID与物料点质量计算，不按视频里可见石块数量统计。

## 2. 训练checkpoint

| 项目 | SmolVLA | π0.5 |
|---|---|---|
| Training updates | 40,000 | 40,000 |
| Global effective batch | 8：每卡4 × 2卡，累积1次 | 8：每卡1 × 2卡，累积4次 |
| Optimizer / learning rate | AdamW / 1×10⁻⁴ | AdamW / 2.5×10⁻⁵ |
| 微调范围 | 冻结VLM；训练action expert、状态及动作相关投影；未使用LoRA | 视觉编码器冻结；VLM语言注意力LoRA rank16；action expert全量训练 |
| 动作标签与限制 | 动作及上一动作标签重建；bucket命令目标变化率上限20 rad/s | 同左 |

- [共享训练契约](../outputs/experiments/smolvla_pi05_repaired_history40k_20261124_01/training_contract.json)
- [SmolVLA 40k checkpoint](../outputs/experiments/smolvla_pi05_repaired_history40k_20261124_01/smolvla/train/checkpoints/step_40000/pretrained_model)
- [π0.5 40k checkpoint](../outputs/experiments/smolvla_pi05_repaired_history40k_20261124_01/pi05/train/checkpoints/040000/pretrained_model)

## 3. 评估指标

| 指标 | SmolVLA：39条有效评估 | π0.5：40条完整评估 |
|---|---:|---:|
| 第一轮达标 | **39/39＝100.0%** | **40/40＝100.0%** |
| 单轮卸料达标率（实际完成轮次） | **302/390＝77.4%** | **239/322＝74.2%** |
| 前5轮全部达标 | **20/39＝51.3%** | **20/40＝50.0%** |
| 10轮全部达标 | **1/39＝2.56%** | **1/40＝2.50%** |
| 至少8轮达标的场景比例 | **23/39＝59.0%** | **8/40＝20.0%** |
| 完成10次物理返回 | **39/39＝100.0%** | **15/40＝37.5%** |
| 5000步超时 | **0/39＝0.0%** | **25/40＝62.5%** |
| 按全部目标轮数计的卸料达标率 | **302/390＝77.44%** | **239/400＝59.75%** |

SmolVLA通过场景：Scene29。π0.5通过场景：Scene11。SmolVLA这39条全部完成10轮；π0.5有15条完成10轮、25条超时。

### 共同39场景的配对统计

这39个场景的seed和reference哈希逐条相同，π0.5的Scene79在此表中排除。

| 指标 | SmolVLA | π0.5 |
|---|---:|---:|
| 单轮卸料达标率（实际完成轮次） | 302/390＝77.4% | 234/312＝75.0% |
| 前5轮全部达标 | 20/39＝51.3% | 20/39＝51.3% |
| 10轮全部达标 | 1/39＝2.56% | 1/39＝2.56% |
| 至少8轮达标的场景比例 | 23/39＝59.0% | 8/39＝20.5% |
| 完成10次物理返回 | 39/39＝100.0% | 14/39＝35.9% |

## 4. 每轮新卸料量分布

### SmolVLA 40k

有效episode 39条，已完成390轮。下表占比均以这390轮为分母。

| 每轮新卸料量 | 次数 | 占比 |
|---|---:|---:|
| ≥50 kg，达标 | **302次** | **77.44%** |
| >0且<50 kg | **46次** | **11.79%** |
| 0 kg | **42次** | **10.77%** |
| 合计 | 390次 | 100% |

目标共390轮，未完成0轮。实际动作数范围：2685–3863步。

### π0.5 40k

有效episode 40条，已完成322轮。下表占比均以这322轮为分母。

| 每轮新卸料量 | 次数 | 占比 |
|---|---:|---:|
| ≥50 kg，达标 | **239次** | **74.22%** |
| >0且<50 kg | **13次** | **4.04%** |
| 0 kg | **70次** | **21.74%** |
| 合计 | 322次 | 100% |

目标共400轮，未完成78轮。实际动作数范围：3104–5000步。

## 5. π0.5 超时发生的轮次

25条均在整条累计5000步时结束；“正在进行”的轮次不计为已完成。

| 已完整完成 | 超时时正在进行 | 场景 |
|---:|---:|---|
| 2轮 | 第3轮 | 15 |
| 4轮 | 第5轮 | 158 |
| 5轮 | 第6轮 | 17、19、35、162 |
| 6轮 | 第7轮 | 2、13、32、88 |
| 7轮 | 第8轮 | 50、130、141、175 |
| 8轮 | 第9轮 | 37、89、98、143、181 |
| 9轮 | 第10轮 | 16、24、31、65、152、189 |

Scene35、50、98超时时已进入返回土堆阶段；其余22条尚未完成当前轮的卸料事件判定。

## 6. 纯模型预测延时

GPU：NVIDIA GeForce RTX 4090。评估结束、所选GPU空闲后顺序测量；batch=1，输入为真实测试观测、三个时刻的完整历史窗口。每模型先预热5次，再测量1次`predict_action_chunk()`，每次输出10步、每步4维动作。

输入预处理与GPU传输在计时前完成，调用前后同步CUDA。计时包含模型内部视觉／语言编码与动作生成，排除checkpoint加载、外部前后处理、仿真、渲染与动作回传CPU。**以下为单次实测值，不是多次统计均值或分位数。**

| 模型 | CUDA同步后的调用耗时 | CUDA Event耗时 |
|---|---:|---:|
| SmolVLA 40k | **405.28 ms** | 405.24 ms |
| π0.5 40k | **650.83 ms** | 650.78 ms |

[完整延时记录](../outputs/experiments/policy_model_latency_20261129_01/steady_state/summary.json)

## 7. 评分修订与证据入口

2026-11-29按用户要求取消“返回时铲斗物料点数必须≤5”的额外条件。原始冻结结果、动作、轨迹、视频均保留，本文采用修订后的汇总。

π0.5 Scene33第一轮卸料159.74 kg，原来因返回时残留10个物料点被判失败，现改为合格。最终合格轮数由238改为239；整条成功数仍为1。SmolVLA没有单独触发该失败条件，统计不变。评分变更通过27项回归测试，并对Scene33的4299步原始观测完成独立轨迹复核。

原始视频保留原来的HUD；涉及修订的统计以新口径JSON和本文为准。所有79条有效评估视频均已通过完整性检查。

- [SmolVLA：新口径汇总](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/jobs/smolvla/scoring_no_empty_bucket/summary.json)
- [π0.5：新口径汇总](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/jobs/pi05/scoring_no_empty_bucket/summary.json)
- [SmolVLA：原始冻结汇总](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/jobs/smolvla/summary.json)
- [π0.5：原始冻结汇总](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/jobs/pi05/summary.json)
- [评分修订计划](../outputs/experiments/evaluation_scoring_no_empty_bucket_20261129_01/plan.json)
- [Scene33完整轨迹复核](../outputs/experiments/evaluation_scoring_no_empty_bucket_20261129_01/scene33_trace_audit.json)

## 8. 逐场景结果

“合格轮数”采用取消残料限制后的口径；最终载荷是评分边界时的车斗新源物料质量。

### SmolVLA

| Scene | 执行动作数 | 完成轮数 | 合格轮数 | 最终载荷（kg） | 整条结果 | 视频 |
|---:|---:|---:|---:|---:|---|---|
| 2 | 3427 | 10/10 | 8 | 1868.6 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/smolvla/scene_0002.mp4) |
| 11 | 2890 | 10/10 | 9 | 2125.4 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/smolvla/scene_0011.mp4) |
| 13 | 3201 | 10/10 | 9 | 2348.9 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/smolvla/scene_0013.mp4) |
| 15 | 3127 | 10/10 | 9 | 2178.2 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/smolvla/scene_0015.mp4) |
| 16 | 3010 | 10/10 | 7 | 1815.0 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/smolvla/scene_0016.mp4) |
| 17 | 3085 | 10/10 | 8 | 1938.2 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/smolvla/scene_0017.mp4) |
| 19 | 3085 | 10/10 | 8 | 1528.0 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/smolvla/scene_0019.mp4) |
| 24 | 3189 | 10/10 | 7 | 1692.6 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/smolvla/scene_0024.mp4) |
| 28 | 3536 | 10/10 | 8 | 2092.8 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/smolvla/scene_0028.mp4) |
| 29 | 2750 | 10/10 | 10 | 1794.8 | 通过 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/smolvla/scene_0029.mp4) |
| 31 | 3006 | 10/10 | 6 | 1640.3 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/smolvla/scene_0031.mp4) |
| 32 | 3100 | 10/10 | 7 | 1655.9 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/smolvla/scene_0032.mp4) |
| 33 | 3112 | 10/10 | 7 | 1938.2 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/smolvla/scene_0033.mp4) |
| 35 | 3084 | 10/10 | 8 | 1347.1 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/smolvla/scene_0035.mp4) |
| 37 | 3200 | 10/10 | 6 | 1064.9 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/smolvla/scene_0037.mp4) |
| 50 | 3204 | 10/10 | 7 | 1118.3 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/smolvla/scene_0050.mp4) |
| 65 | 2998 | 10/10 | 8 | 1714.1 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/smolvla/scene_0065.mp4) |
| 80 | 2814 | 10/10 | 8 | 1741.8 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/smolvla/scene_0080.mp4) |
| 82 | 3321 | 10/10 | 8 | 2104.0 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/smolvla/scene_0082.mp4) |
| 88 | 2878 | 10/10 | 8 | 2017.7 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/smolvla/scene_0088.mp4) |
| 89 | 3863 | 10/10 | 9 | 2119.3 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/smolvla/scene_0089.mp4) |
| 98 | 3178 | 10/10 | 9 | 1912.1 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/smolvla/scene_0098.mp4) |
| 106 | 2891 | 10/10 | 7 | 1688.2 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/smolvla/scene_0106.mp4) |
| 107 | 2997 | 10/10 | 9 | 1778.9 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/smolvla/scene_0107.mp4) |
| 112 | 2703 | 10/10 | 9 | 2060.5 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/smolvla/scene_0112.mp4) |
| 119 | 3199 | 10/10 | 6 | 1155.6 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/smolvla/scene_0119.mp4) |
| 130 | 2685 | 10/10 | 8 | 1751.3 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/smolvla/scene_0130.mp4) |
| 136 | 3403 | 10/10 | 7 | 1965.2 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/smolvla/scene_0136.mp4) |
| 141 | 2983 | 10/10 | 8 | 1427.1 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/smolvla/scene_0141.mp4) |
| 143 | 3646 | 10/10 | 8 | 1230.2 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/smolvla/scene_0143.mp4) |
| 149 | 2855 | 10/10 | 7 | 1985.9 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/smolvla/scene_0149.mp4) |
| 152 | 2883 | 10/10 | 7 | 2173.2 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/smolvla/scene_0152.mp4) |
| 158 | 3085 | 10/10 | 6 | 995.5 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/smolvla/scene_0158.mp4) |
| 160 | 3232 | 10/10 | 7 | 1592.6 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/smolvla/scene_0160.mp4) |
| 162 | 3097 | 10/10 | 9 | 1864.9 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/smolvla/scene_0162.mp4) |
| 175 | 2851 | 10/10 | 6 | 1107.9 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/smolvla/scene_0175.mp4) |
| 181 | 3219 | 10/10 | 7 | 1704.6 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/smolvla/scene_0181.mp4) |
| 187 | 2889 | 10/10 | 8 | 2157.4 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/smolvla/scene_0187.mp4) |
| 189 | 3232 | 10/10 | 9 | 2465.8 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/smolvla/scene_0189.mp4) |

### π0.5

| Scene | 执行动作数 | 完成轮数 | 合格轮数 | 最终载荷（kg） | 整条结果 | 视频 |
|---:|---:|---:|---:|---:|---|---|
| 2 | 5000 | 6/10 | 4 | 1011.5 | 5000步超时 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/pi05/scene_0002.mp4) |
| 11 | 3516 | 10/10 | 10 | 2429.0 | 通过 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/pi05/scene_0011.mp4) |
| 13 | 5000 | 6/10 | 6 | 1289.0 | 5000步超时 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/pi05/scene_0013.mp4) |
| 15 | 5000 | 2/10 | 2 | 692.3 | 5000步超时 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/pi05/scene_0015.mp4) |
| 16 | 5000 | 9/10 | 7 | 2368.5 | 5000步超时 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/pi05/scene_0016.mp4) |
| 17 | 5000 | 5/10 | 5 | 1411.0 | 5000步超时 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/pi05/scene_0017.mp4) |
| 19 | 5000 | 5/10 | 4 | 984.9 | 5000步超时 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/pi05/scene_0019.mp4) |
| 24 | 5000 | 9/10 | 6 | 1836.3 | 5000步超时 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/pi05/scene_0024.mp4) |
| 28 | 3583 | 10/10 | 9 | 2449.6 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/pi05/scene_0028.mp4) |
| 29 | 4850 | 10/10 | 8 | 1544.5 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/pi05/scene_0029.mp4) |
| 31 | 5000 | 9/10 | 6 | 1645.6 | 5000步超时 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/pi05/scene_0031.mp4) |
| 32 | 5000 | 6/10 | 6 | 1693.2 | 5000步超时 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/pi05/scene_0032.mp4) |
| 33 | 4299 | 10/10 | 5 | 1001.0 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/pi05/scene_0033.mp4) |
| 35 | 5000 | 5/10 | 5 | 1352.4 | 5000步超时 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/pi05/scene_0035.mp4) |
| 37 | 5000 | 8/10 | 5 | 1160.8 | 5000步超时 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/pi05/scene_0037.mp4) |
| 50 | 5000 | 7/10 | 4 | 990.5 | 5000步超时 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/pi05/scene_0050.mp4) |
| 65 | 5000 | 9/10 | 5 | 1389.3 | 5000步超时 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/pi05/scene_0065.mp4) |
| 79 | 4217 | 10/10 | 5 | 1208.4 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/pi05/scene_0079.mp4) |
| 80 | 3855 | 10/10 | 8 | 2359.7 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/pi05/scene_0080.mp4) |
| 82 | 3826 | 10/10 | 8 | 2391.6 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/pi05/scene_0082.mp4) |
| 88 | 5000 | 6/10 | 5 | 1149.9 | 5000步超时 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/pi05/scene_0088.mp4) |
| 89 | 5000 | 8/10 | 7 | 1602.8 | 5000步超时 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/pi05/scene_0089.mp4) |
| 98 | 5000 | 8/10 | 7 | 1416.7 | 5000步超时 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/pi05/scene_0098.mp4) |
| 106 | 4292 | 10/10 | 7 | 1906.5 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/pi05/scene_0106.mp4) |
| 107 | 4954 | 10/10 | 9 | 2066.5 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/pi05/scene_0107.mp4) |
| 112 | 4810 | 10/10 | 7 | 1836.9 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/pi05/scene_0112.mp4) |
| 119 | 4261 | 10/10 | 9 | 1927.8 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/pi05/scene_0119.mp4) |
| 130 | 5000 | 7/10 | 7 | 2262.4 | 5000步超时 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/pi05/scene_0130.mp4) |
| 136 | 4096 | 10/10 | 7 | 2263.4 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/pi05/scene_0136.mp4) |
| 141 | 5000 | 7/10 | 5 | 1240.8 | 5000步超时 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/pi05/scene_0141.mp4) |
| 143 | 5000 | 8/10 | 4 | 1038.4 | 5000步超时 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/pi05/scene_0143.mp4) |
| 149 | 4739 | 10/10 | 6 | 1448.2 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/pi05/scene_0149.mp4) |
| 152 | 5000 | 9/10 | 5 | 1422.2 | 5000步超时 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/pi05/scene_0152.mp4) |
| 158 | 5000 | 4/10 | 2 | 713.3 | 5000步超时 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/pi05/scene_0158.mp4) |
| 160 | 3104 | 10/10 | 8 | 2183.8 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/pi05/scene_0160.mp4) |
| 162 | 5000 | 5/10 | 3 | 714.0 | 5000步超时 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/pi05/scene_0162.mp4) |
| 175 | 5000 | 7/10 | 5 | 1400.8 | 5000步超时 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/pi05/scene_0175.mp4) |
| 181 | 5000 | 8/10 | 5 | 1374.3 | 5000步超时 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/pi05/scene_0181.mp4) |
| 187 | 4867 | 10/10 | 7 | 1864.4 | 存在不合格轮次 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/pi05/scene_0187.mp4) |
| 189 | 5000 | 9/10 | 6 | 1922.6 | 5000步超时 | [MP4](../outputs/experiments/smolvla_pi05_repaired40k_test40_20261126_01/videos/pi05/scene_0189.mp4) |

