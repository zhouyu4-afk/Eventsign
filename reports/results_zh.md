# EventSign 轨迹输入版：自主注册 + 背景 cohort（结果与实现说明）

这是论文 *EventSign: Dual-Factor Air-Writing Authentication Using Event Cameras* 后半段的最小实现。用法见 `README.md`（英文）。

- **输入**：已经重建好的书写轨迹（x, y, t），不做事件预处理、手部检测跟踪或轨迹平滑。
- **流程**：轨迹直接进入密码内容模型（§6.2）和书写行为模型（§6.3），再经带下限的双因子融合（§6.4），输出 ACCEPT / REJECT。
- **配套的 RAW 事件数据版本**：`../eventsign_minimal`。

## 角色

| 用户 | 角色 | 文件夹里的数据 |
|---|---|---|
| user1、user2 | 自主用户：谁注册、注册哪个密码由用户决定（可能只有一人注册） | `data/<user>/<密码>/s1-s5.csv`（F8J2W7、M2H9、R4T5 各 5 次） |
| user3、user4 | 背景 cohort：预先注册、只作负样本，不能注册或验证 | 只有行为特征序列，在 `weights/cohort.npz`（按密码 SHA-256 索引） |

每个新账户的负样本（全部是同一密码）：

1. 背景 cohort：user3、user4 各 5 次，共 10 条。第 i 次放入第 (i−1) mod 3 槽，因此每个留一折都留出每个 cohort 用户的一部分。
2. 已注册的其他账户：每个 3 条（它们的注册轨迹）。
3. 训练书写者单字符合成：3 槽 × 10 人，共 30 条。

三者在 `account.assemble_negatives` 中按上面的顺序拼接；`tools/calibrate.py` 调用同一个函数，所以标定和 `enroll` 看到的负样本完全一致。

## 目录

```
eventsign.sh              入口：enroll / verify
demo.sh                   三种注册情形的演示
eventsign/
  trajectory.py           读取轨迹；时间归一化；两个分支的 9 维特征 (Eq. 6-9)
  encoders.py             CNN-BiLSTM 编码器（密码 / 行为，各 128 维）
  account.py              §6.1-6.3 account profile；负样本 = cohort + 已注册账户 + 合成
  negatives.py            §6.3 用训练书写者单字符合成同密码负样本
  fusion.py               §6.4 floored fusion
  native.py, csrc/dtw.c   DTW 对齐（C，ctypes）
  config.py               全部参数
  cli.py                  命令行
weights/
  password_encoder.pth    fold-0 密码编码器（未改动）
  behavior_encoder.pth    fold-0 行为编码器（未改动）
  char_library.npz/.json  合成负样本用的训练集单字符库
  cohort.npz              背景 cohort（tools/build_cohort.py 生成）
  calibration.json        全局阈值（tools/calibrate.py 生成）
data/
  <user>/<密码>/s1-s5.csv user1、user2
  manifest.json           每个文件的来源文件名和 SHA-256
tools/
  build_data.py           复制 user1、user2 的演示轨迹到 data/（校验 SHA-256）
  build_cohort.py         由 user3、user4 的源轨迹生成 weights/cohort.npz（校验 SHA-256）
  calibrate.py            §8.1 阈值标定 + 固定阈值评估 + 20 折交叉拟合
reports/
  evaluation_cal-all.json 部署阈值的标定与评估
  evaluation_cal-cv.json  20 折交叉拟合
  demo.log                demo.sh 的完整输出
```

## 流程与论文的对应

| 论文 | 实现 | 参数 |
|---|---|---|
| §5.3 特征 (Eq. 6-9) | `trajectory.*_features` | x, y, t_rel, v_x, v_y, φ(\|v\|), φ(\|a\|), φ(\|j\|), φ(κ)；96 点 |
| §6.1 注册 | `account.enroll` | n = 3 |
| §6.2 密码分数 (Eq. 11-12) | `account.score_features` | z_ref = normalize(mean z_k)，s_c = z_q·z_ref |
| §6.3 行为原型 | `account.build_profile` | e_ref = normalize(mean e_k) |
| §6.3 DTW 模板 / SVM | `account.build_profile` | 以第 1 条为参考做 DTW 平均；64 窗 × 9 特征 = 576 维残差；每个正样本 16 个高斯增强；线性 SVM，C = 1，class-balanced |
| §6.3 负样本 | `account.negative_bank` | 背景 cohort + 同密码的其他注册账户 + 训练书写者合成（见「角色」） |
| §6.3 OOF 与 CDF (Eq. 14) | `account.build_profile` | 留一（第 k 条与第 k 槽负样本一起留出）；s_b = ½F_NN + ½F_SVM |
| §6.4 融合 (Eq. 15-16) | `fusion.decide` | s_c ≥ τ_pwd ∧ s_b ≥ τ_b ∧ w_c·s̃_c + (1−w_c)·s̃_b ≥ τ_f |
| §8.1 标定 | `tools/calibrate.py` | 两个下限取真实分数的 1% 分位；对每个 w_c，τ_f 取使 Type-IIb 成功率 ≤ 5% 的最小值；w_c 取真实接受率最高者 |

## 数据与模型

**轨迹**

- 双相机数据集中 user1–4 的 RGB 轨迹，6 个密码 × 5 次，共 120 条。坐标为像素，时间单位为微秒。
- 来源清单：`event_sign_sandbox/air25_new_attack_20261114/replay/execution/records.json`（`dataset = real_rgb`）。
- 文件夹里只复制 user1、user2 的 3 个演示密码；user3、user4 只以行为特征的形式进入 `cohort.npz`。

**模型**：两个编码器都是 fold-0 的原始权重，未做任何微调。

| 文件 | SHA-256 |
|---|---|
| `password_encoder.pth` | `79a41481…4f44` |
| `behavior_encoder.pth` | `c6dbaa4c…7b85` |

fold-0 划分中各用户的角色：

| 用户 | 编码器训练中的角色 | 这里的角色 |
|---|---|---|
| user4 | 训练集 | cohort |
| user1 | 选 checkpoint | 自主用户（结果略偏乐观） |
| user2 | 测试集，从未见过 | 自主用户（结果干净） |
| user3 | 测试集，从未见过 | cohort |

## 结果

### 评估设计（`tools/calibrate.py`）

- **single**：一个自主用户单独注册（负样本 = cohort + 合成）。另一人未注册，用 5 次全部去写同一密码冒充。
- **both**：两人先后注册，两种先后顺序都算。先注册的账户不含后来者；后注册的账户把先注册者的注册轨迹也当负样本。另一人用第 4–5 次冒充。
- **阈值**：在 single 情形、6 个密码上标定（24 条真实请求）。Type-IIb 标定用 Air25 validation，评估用 Air25 test。
- **样本内**：阈值固定后在同样的用户和密码上评估。
- **交叉拟合**：20 种「3 个密码标定、另 3 个评估」的划分汇总，每个密码都在样本外被评估。
- cohort 用户在每个账户的负样本里，不能再当公平的攻击者，所以没有「第三人」冒充的评估。

### 部署阈值（`weights/calibration.json`）

| τ_pwd | τ_b | w_c | τ_f |
|---|---|---|---|
| 0.5810 | 0.7907 | 0.5 | −∞ |

- τ_pwd 等于 24 条真实请求中最低的密码分数（user2 R4T5 第 5 次），τ_b 同理。
- τ_f = −∞：两个下限之后已没有 Type-IIb 超过 5%，融合阈值不起作用。

### 接受率

| 请求 | single 样本内 | both 样本内 | single 交叉拟合 | both 交叉拟合 |
|---|---|---|---|---|
| 本人 | 100%（24/24） | 97.9%（47/48） | **84.2%** | **84.2%** |
| 另一人写同一密码 | 8.3%（5/60） | 10.4%（5/48） | **5.0%** | **6.3%** |
| 本人写错密码 | 0.8% | 0.8% | 0.5% | 0.5% |
| 另一人写错密码 | 0% | 0% | 0% | 0% |
| Type-IIb（Air25 test） | 3.3% | 3.2% | 2.2% | 2.1% |

- 不看阈值的 AUC（本人 vs. 另一人写同一密码）：s_b 0.996，融合分数 0.997（single）。
- 交叉拟合中 τ_pwd 在 0.581–0.880 之间变化，τ_b 在 0.791–0.930 之间。
- 样本内另一人被接受的 5 次全部来自 A7K3（user2 冒充 user1，2 次）和 C3N9X4（user1 冒充 user2，3 次），不在演示的 3 个密码里。
- both 情形中，后注册的账户明显更难冒充（A7K3：先注册账户 2/2 被冒充，后注册账户 1/2；C3N9X4：2/2 对 0/2）。先注册者重新注册一次，就能把后来者加入负样本。

**按密码的本人接受率（single 交叉拟合）**

| A7K3 | C3N9X4 | F8J2W7 | M2H9 | R4T5 | U6E2Y8 |
|---|---|---|---|---|---|
| 95% | 90% | 95% | 100% | **45%** | 80% |

R4T5 在样本外只有 45%：user2 的 R4T5 第 5 次密码分数只有 0.581，阈值由其他密码标定时常常高于它。演示里 R4T5 全部通过，是因为部署阈值正好由这条轨迹定下。

### 演示（`demo.sh`，日志 `reports/demo.log`）

| 情形 | 本人 | 另一人写同一密码 | 本人写错密码 |
|---|---|---|---|
| A 只有 user1 注册 | 6/6 | 0/15（user2 未注册，第 1–5 次） | 0/12 |
| B 只有 user2 注册 | 6/6 | 0/15（user1 未注册，第 1–5 次） | 0/12 |
| C 两人都注册（user1 先） | 12/12 | 0/12（已注册，第 4–5 次） | 0/24 |

合计 114/114 判定正确，与 `evaluation_cal-all.json` 中按账户的预测一致。需要注意：

- **样本内**：阈值标定用了 user1、user2 的这些轨迹，演示结果比交叉拟合乐观。
- **两处余量很小**：user2 R4T5 第 5 次（本人）s_c = 0.581，正好等于 τ_pwd；user1 F8J2W7 第 4 次冒充 user2-pw1，s_b = 0.779，只比 τ_b 低 0.012。
- **注册顺序**：若 C 改为 user2 先注册，user1-pw3（R4T5，后注册）会拒绝 1/2 次本人。

### 角色轮换（为什么 user1 + user2 自主、user3 + user4 作 cohort）

同一设计（cohort 5 次 + 合成，single 标定），换不同的用户组合，single 交叉拟合：

| 自主用户 | cohort | 本人 | 另一人写同一密码 | Type-IIb | AUC s_b |
|---|---|---|---|---|---|
| **user1 + user2** | user3 + user4 | 84% | 5.0% | ≈2% | 0.996 |
| user1 + user3 | user2 + user4 | 74% | 4.7% | ≈2% | 0.98 |
| user1 + user4 | user2 + user3 | 82% | 2.0% | ≈2% | 0.999 |
| user2 + user3 | user1 + user4 | 79% | 50% | 0% | 0.884 |
| user2 + user4 | user1 + user3 | 87% | 13% | 0% | 0.949 |
| user3 + user4 | user1 + user2 | 80% | 75% | 0% | 0.781 |

当前组合属于最好的一档。user3 与 user2、user4 之间容易混淆，这些人作为自主用户互相冒充时结果差很多；所以本结果不能代表任意两个人。不加合成负样本时，各组合的 Type-IIb 一般为 9–15%。

## 与论文文字的差异

1. **输入是 RGB 轨迹，不是事件相机轨迹。** 没有 §5.1 的滤波、§5.2 的检测跟踪和 §5.3 的 Laplacian 平滑，轨迹文件原样使用。
2. **密码分支的预处理。** 原点取中位数，尺度取 P5–P95 范围的一半，按弧长重采样到 96 点，因为发布的密码编码器就是这样训练的。行为分支按论文 §5.3（首点原点、P95 尺度、按点序号插值）。
3. **固定 96 点。** 两个编码器都在 96 点上训练，没有用 Eq. 5 的自适应点数。
4. **时间归一化。** 时间统一归一化到 10 秒跨度（编码器的训练约定）。
5. **速度分量的变换。** v_x、v_y 存为 clip(sign·log(1+|v|), ±8)；论文只写了模长类特征的 φ。
6. **训练损失。** 行为编码器的训练损失是余弦对比损失（margin 0.3），不是 Eq. 13 的 triplet loss。密码编码器是 Eq. 10 加 0.1 倍 SupCon。
7. **编码器见过部分用户。** fold-0 训练集含 user4（cohort），user1 用于选 checkpoint（见「数据与模型」）。
8. **背景 cohort 是本实现的扩展。** 论文 §6.3 的负样本是同密码的其他注册用户，没有时用合成负样本。这里另外预先注册了 user3、user4 作为固定的真实负样本，并且始终加入合成负样本，以便只有一人注册时也有真实的同密码负样本。cohort 只覆盖 F8J2W7、M2H9、R4T5；其他密码注册时没有 cohort 负样本，而阈值是在有 cohort 的条件下标定的。
9. **阈值在本地数据上重新标定。** 规则按 §8.1，但标定人群只有 user1、user2 的单人注册账户：
   - 24 条真实请求，Type-IIb 用 Air25 拼接轨迹代替真实观察模仿；
   - 阈值全局统一，不按用户调；
   - 标准化统计量由四类请求每类等权计算。
10. **数值可复现性。** 下限取最低的那条真实分数，所以同一条轨迹在标定和验证时的分数必须完全一致。为此关闭了 TF32，编码器逐条推理，三个查询分数按行用 float64 计算。在同一台机器上，同一条轨迹的分数与批次无关、逐位一致；不同 GPU 型号或 CPU 之间没有验证过。
11. **已有 profile 不自动更新。** 后来者注册同一密码时，先注册者的 profile 不变，需要重新注册才能把后来者加入负样本。
12. **合成负样本的构造。** 3 槽 × 10 名训练书写者（AirLetters + 本地 EC 书写者）。字符之间按原 `synthetic_transition_full_20261115/generate.py` 的规则线性桥接，随机数由密码派生。
13. **账户 SVM 的随机种子。** 高斯增强的种子由密码哈希加注册数据决定，与账户名无关。
14. **未实现的部分。** 回放检测（τ_r）、识别模式与归属边际 δ_m、事件洪泛防御、多相机部署。
15. **存储。** profile 和 `cohort.npz` 只存密码的无盐 SHA-256（用于查找同密码的账户和 cohort），不是安全存储方案；4–6 位的密码可以被穷举。profile 中还保存注册轨迹的行为特征序列，供以后的注册者作负样本。

## 复现

```bash
P=${PYTHON:-python3}                          # 与 eventsign.sh 相同的解释器
# 源数据默认在 ../event_sign_sandbox/ 下，可用 EVENTSIGN_RECORDS、EVENTSIGN_AIR25 覆盖
$P tools/build_data.py                         # data/（user1、user2；默认 F8J2W7,M2H9,R4T5）
$P tools/build_cohort.py                       # weights/cohort.npz（user3、user4；同样 3 个密码）
$P tools/calibrate.py                          # weights/calibration.json + reports/evaluation_cal-all.json
$P tools/calibrate.py --cal-passwords cv       # reports/evaluation_cal-cv.json
./demo.sh > reports/demo.log
```
