# CLAUDE.md

本仓库的工作指引。

## 一句话:两层结构

本仓库分**两层**,当前活跃工作集中在第二层:

1. **算法基础(已完成、已发表):** **Fairy2i-W2** 量化算法 —— 把实数 LLaMA-2 7B
   转成复数 `{±1, ±i}` 权重,等效 2 bit/参数。这是**给定的基础**,对应
   `arXiv-2512.02901v3/` 里的论文(arXiv:2512.02901)以及 `model_module/`、
   `train/`、`eval/`、`dataset/` 的代码。**arXiv 那份源文件只读、绝不修改** ——
   它是我们工作所基于的算法。
2. **当前研究(我们正在投的论文,草稿在 `complex_llm/`):** 面向边缘端**高效部署**
   这些复数 `{±1, ±i}` LLM 的**硬件加速器 + KV-cache 量化**方案。新工作都在这一层,
   仓库根目录下几乎所有未跟踪脚本都服务于此。

## 仓库与协作

- 本地 `origin` = `git@github.com:PKULab1806/Fairy2i-W2.git`(上游实验室仓库,
  已发表的 Layer 1 代码)。
- **我自己的工作仓库 = `https://github.com/jairitAge/Fairy`**(我是 **jairitAge /
  Qianxu Wang / 王乾旭**)。它与本地 `origin` **历史无关**,代码放在该仓库的
  `Fairy2i-W2/` 子目录下。分支:
  - `main` —— KV-cache int8 / fake_int8 实验。
  - `wga/chip-codesign` —— 芯片协同设计(多 `model_module/quantizer.py` 等)。
- 比对进展时**只看我(jairitAge / Qianxu Wang)的提交**,合作者(如 Dylanwga
  / guoanwang 等)的提交不必参考。
- 现状:**本地工作区是最新的** —— 包含了 `jairitAge/Fairy` 上的内容,且多出若干
  Layer 2 脚本和未提交改动;`jairitAge/Fairy` 是较早的快照。

## 第一层 —— Fairy2i-W2 算法(基础)

把预训练的实数 LLaMA-2 7B 线性层转成等价的**宽线性(widely-linear)复数形式**,
再做相位感知的低比特量化 —— 复用已有 checkpoint,而非从零训练复数模型。
已发布产物:HuggingFace `PKU-DS-LAB/Fairy2i-W2`、arXiv:2512.02901。

三个核心点(数学细节见 `README.md`):
1. **宽线性变换** —— 实数层 `R`(2n×2m)→ 复数 `U,W`(n×m),使
   `y = U·x + W·x̄`。无损且唯一,保持前向计算不变。
2. **相位感知量化** —— 复数权重按角度吸附到码本 `{±1, ±i}`(四次单位根),配
   逐轴 scale。QAT 保留全精度 master 权重,用 STE 梯度。
3. **递归残差量化** —— `W_q ≈ Σ_{t<T} W^(t)`。`W2` 取 `T=2`(等效 2 bit);
   `W1` 取 `T=1`(1 bit)。

因为每个权重都在 `{±1, ±i}`,激活×权重是**免乘法的**(符号翻转 + 实/虚部交换 +
累加)—— 这正是第二层硬件所利用的性质。

## 第一层目录

已发布管线(已纳入版本管理,`README.md` 有文档):
- `model_module/quantization.py` —— STE 自动求导函数(`PhaseQuantSTE`、
  `PhaseQuantSTE_V2..V4`、`BitNetQuantSTE`、`BitNet1_58QuantSTE`)及
  `apply_*_quantization` 辅助函数;还有 fake-FP8(`fake_fp8_e4m3*`)。
- `model_module/qat_modules.py` —— `nn.Linear` 子类
  `QATLinearComplexPhaseV1..V4`(含 `*Split`、`*SplitTwoStage`)与
  `QATLinearBitNet`。入口:**`replace_modules_for_qat(model, method,
  skip_lm_head)`** 把 Linear 换成 QAT 层;**`convert_to_inference_mode(model)`**
  折叠成 `InferenceOptimizedComplexPhase` 以加速推理。
- `dataset/` —— `sample.py`(从 RedPajama-1T 采样约 100B token)、
  `padding_and_cut.py`(切成 2048-token 对齐块)。
- `train/` —— `train.py`、`train.sh`(accelerate + DeepSpeed ZeRO-1)、
  `mydatacollator.py`(自定义 collator,见下方注意事项)、`complexnet_config.yaml`。
- `eval/` —— `eval_ppl.py[.sh]`(Wikitext-2 / C4 PPL)、`eval_task.py[.sh]`
  (lm-eval 零样本)、`eval_utils.py`。

`method` 可选值:`bitnet`、`complex_phase_v1`、`complex_phase_v2`(← Fairy2i-W2
默认)、`complex_phase_v3`、`complex_phase_v4`。

## 第二层 —— 正在投的论文(`complex_llm/`,活跃工作)

草稿标题:**《Accelerating Complex-Valued LLM with Flex Adder Tree and Two-Tier
KV Cache Quantization》**(IEEE 会议格式;北大集成电路学院)。`complex_llm/` 里的
草稿**很粗** —— `1_introduction`..`5_evaluation.tex` 多为骨架,真正的逻辑在
`1_introduction.tex` 的 `\begin{comment}` 注释块里(一段详细中文大纲)。**先读那段
注释**,它是叙事意图的事实来源。

目标:复数 `{±1, ±i}` LLM 的高效**边缘端推理**。两个挑战、两个贡献:

1. **分组累加 → Flex Adder Tree(灵活加法器树)。** 复数 GEMM 会交换实/虚部,且
   实部与虚部的 scale 不同,无法在同一棵普通加法器树里直接累加。朴素做法是
   *双通道(dual-channel)*加法器树,但计算单元翻倍(浪费面积/静态功耗)。
   **Flex Adder Tree**(三输入/两输出加法器、传输门做 mux)用一套结构支持任意
   重分组。同时处理 activation–weight GEMM(免乘法)和 activation–activation
   GEMM(真实乘法,因无乘法器而用 **bit-serial** 实现)。
2. **KV cache → Two-Tier Quantization(两级量化)。** 复数量化压缩的是*权重*,
   并未压 KV cache;更糟的是 KV 拆成实/虚部后体积反而*变大*。Hadamard 旋转
   (QuaRot 一类)在这里**不可用**:把逆 Hadamard 融进 `{±1, ±i}` 权重会产生
   `a+bi` 元素,破坏免乘法性。**两级量化**改为把每组内的 channel 分成
   outlier/非 outlier 两批、各用一套 scale,用 0/1 mask 标记;并利用 token 间
   per-channel 分布相近,**多 token 共享一个 mask** 降低开销 —— 该方案恰好契合
   Flex Adder Tree 的任意分组能力。

硬件目标架构:加法器树阵列 + 向量单元 + 外部 CPU。评测计划:整体 PPA、
朴素双通道 vs Flex Adder Tree 的面积/功耗、以及不同量化方法的精度对比。

### 支撑实验(仓库根目录的未跟踪脚本)

服务于第二层的在研代码 —— 视为草稿,不是稳定 API:
- **两级 KV-cache 量化**(挑战 2):`kv_cache_int8.py`、`kv_cache_int8_fake.py`、
  `kv_cache_int8_full.py`、`analyze_kv_outliers.py`;精度评测走
  `eval/fake_int8_ppl.py`、`eval_task_fake_int8.py`、`quantizer.py`
  (INT-N / FP4 分块量化器)。
- **权重复用 / 分组**(加法器树一侧 —— 量化块能否在矩阵内共享):
  `analyze_reuse_1bit.py`、`analyze_reuse_bit2*.py`、`batch_export_reuse_blocks.py`、
  `summarize_reuse_blocks.py`、`verify_reuse.py`、`split_bit2.py`。
- **离群值 / 权重统计**(mask 设计):`analyze_activation_outliers.py`、
  `analyze_token_outliers.py`、`weight_stats.py`。
- **权重导出**:`export_phase_v1_qw.py`、`batch_export_analyze.py`(把量化权重
  导出成 CSV 供上面的分析脚本用)。
- `simple_v2_generate.py`、`download_data.py`。
- 笔记:`log.md`(带日期的命令日志)、`dataflow.md`、`readme_01.md`。

已修改但未提交的受控文件(`model_module/qat_modules.py`、
`model_module/quantization.py`)在已发表算法之上携带了第二层新增内容
(two-stage split 模块、fake-FP8 / fake-INT 例程)。

## 常用命令

```bash
# 训练(多机 accelerate + DeepSpeed;需一台 8 卡节点)
cd train && bash train.sh          # method 固定为 complex_phase_v2

# 困惑度(Wikitext-2 / C4)
cd eval && bash eval_ppl.sh

# 零样本任务(lm-eval)
cd eval && bash eval_task.sh
```

代码里加载并量化模型(摘自 `README.md`):
```python
from model_module.qat_modules import replace_modules_for_qat, convert_to_inference_mode
replace_modules_for_qat(model, "complex_phase_v2", skip_lm_head=False)
convert_to_inference_mode(model)
```

## 约定与坑

- **基座模型始终是 LLaMA-2 7B**;只替换 Linear 层。W2 会**替换** `lm_head`
  (`skip_lm_head=False`)。
- 自定义 `MyDataCollatorForLanguageModeling` 必须能从
  `transformers.data.data_collator.MyDataCollatorForLanguageModeling` 导入 ——
  把 `train/mydatacollator.py` 拷进已安装的 transformers 包(训练脚本是从那里
  import,而非本地)。
- `.gitignore` 排除 `complex_llm/`(我们在写的论文草稿)和
  `arXiv-2512.02901v3/`(所基于的基础论文 —— 只读、绝不修改)——**两者都不要
  commit / push**。同时排除权重/激活 dump(`*.csv`、`*.png`、`*.pt`、
  `*.safetensors`)、`results/`、`dumps*/` 以及本地数据集目录。
- 环境:`pip install torch transformers safetensors huggingface_hub accelerate
  datasets lm-eval`。训练用 conda 环境 `newcomplex` 和 flash-attention-2。

## 委派给 Codex

按全局规则,主动把大型多文件实现、二次意见代码审查、以及复杂调试委派给
Codex(`mcp__codex__codex`)。
