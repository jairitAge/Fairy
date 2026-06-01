# 文件功能

## 权重量化/导出
- **export_phase_v1_qw.py**  
  - 功能：将实值权重拆分为 U/W 的实部/虚部，按 PhaseQuant V1 量化，导出原始 ±1/0 代码与 2-bit 编码（bit1=轴 0/1，bit0=符号 0/1），以及量化后的实/虚权重和可视化组合 CSV。  
  - 输出（文件名中的 `<layer>` 为层名替换 `.`→`_`）：
    - `<layer>_U_code_bit2_01.csv` / `<layer>_W_code_bit2_01.csv`：2-bit 字符串矩阵，单元形如 `00/01/10/11`（前一位为轴 0=real,1=imag；后一位为符号 0=正,1=负）。
    - `<layer>_U_code_re.csv` / `<layer>_U_code_im.csv`（同理 W）：量化后的实部/虚部权重浮点矩阵。
    - `<layer>_U_code_vis.csv`（可选，受 `--vis_size` 限制）：把 re/imag 拼成可视化 patch 的矩阵，便于观察模式。
    - 运行日志会提示保存路径，方便后续 `split_bit2.py` 继续拆分。  
  - 典型用法：  
    ```
    python export_phase_v1_qw.py \
      --model_path <ckpt_or_repo> \
      --layer_name model.layers.0.self_attn.q_proj \
      --device cpu \
      --vis_size 128 \
      --output_dir dumps_qproj
    ```

- **split_bit2.py**  
  - 功能：把 2-bit CSV（00/01/10/11 字符串）拆成 bit1（轴）和 bit0（符号）两个 CSV。  
  - 输出：`<out_prefix>_bit1.csv`、`<out_prefix>_bit0.csv`（纯 0/1 矩阵）。  
  - 用法：`python split_bit2.py --csv dumps/U_code_bit2.csv --out_prefix dumps/U_code_split`

## 复用检测
- **analyze_reuse_bit2.py**  
  - 功能：对 2-bit 编码矩阵计算行/列的可复用关系（相同 / 全局符号翻转 / 按轴翻转），支持分块、Markdown 输出、并查集组件。  
  - 输出：Markdown，包含每块/全矩阵的 pairs、identical、flip 计数，组件列表（indices+codes）及按 size 排序摘要。  
  - 用法示例：  
    ```
    python analyze_reuse_bit2.py \
      --csv dumps/U_code_bit2.csv \
      --rows -1 --cols -1 \
      --block_rows 8 --block_cols 128 \
      --dump_components \
      --output reuse_bit2.md
    ```

- **analyze_reuse_1bit.py**  
  - 功能：对 1-bit 矩阵（0/1）统计复用。可选：  
    - `--include_flip`：允许全翻转视为可复用。  
    - `--allow_oneoff`：Hamming<=1 也算匹配（并查集方式）。  
    - `--base_oneoff`：以基准向量贪心分组，仅允许与基准 Hamming<=1。  
  - 输出（Markdown）：
    - 每块/全矩阵：`pairs`（配对数）、`identical`、`flipped`、`total_reuse`、`component_reuse`、`component_reuse_extra（只需要看这个）`、`total_nodes`；百分比已计算。
    - 若 `--dump_components`：列出每个组件的 `size`、`idx`（成员索引）、`codes`（二进制字符串），并提供按 size 排序的 `components_sorted_by_size`。
    - 当 `--base_oneoff`：组件里会标注 `base=`，表示该组的基准向量索引。
  - 用法示例：  
    ```
    python analyze_reuse_1bit.py \
      --csv dumps_qproj/U_code_qproj_split_bit1.csv \
      --rows 8 --cols 2048 \
      --block_rows 8 --block_cols 512 \
      --allow_oneoff --dump_components \
      --output reuse_1bit_bit1.md
    ```

- **batch_export_reuse_blocks.py**  
  - 功能：批量遍历模型中维度为偶数的 Linear 层，导出 U/W 2-bit 编码并拆分 1-bit，然后对四个行窗口（起始、约 1/3、约 2/3、末尾，大小 rows=block_rows，cols=block_cols 起始 0）做 1-bit 复用分析（默认允许 oneoff、禁用 flip、基准分组，dump components）。每个层单独文件夹存放 bit2/bit1/bit0 及四个 reuse 报告。  
  - 输出（每层文件夹）：
    - `<safe>_U/W_code_bit2_01.csv`，对应 bit1/bit0：`<safe>_U/W_code_split_bit1/0.csv`。
    - `reuse_U_bit1.md` 等 4 份报告：每个 block 的统计与组件列表。
  - 用法：  
    ```
    python batch_export_reuse_blocks.py \
      --model_path <ckpt_or_repo> \
      --output_dir dumps_reuse_blocks \
      --device_map cpu \
      --dtype bfloat16 \
      --max_layers 50 \
      --block_rows 8 \
      --block_cols 2048
    ```

- **summarize_reuse_blocks.py**  
  - 功能：汇总 `dumps_reuse_blocks` 下的 reuse_U/W_bit1/bit0 报告，取每个 block（axis=col, denom=2048）中 size 最大的前 16 个组件，求 size 总和并列出 base:size 对。  
  - 输出：`reuse_summary.md` 表格，列出 layer/report/block、Top16 size 总和、各 base:size。  
  - 用法：`python summarize_reuse_blocks.py --root dumps_reuse_blocks --output reuse_summary.md`

## 激活异常值分析
- **analyze_activation_outliers.py**  
  - 功能：对指定层的 q_proj / gate_proj 输入激活做样本级 outlier 分析。默认将 Linear 替换为 complex_phase_v1（跳过 lm_head），用 mean+3std 动态阈值；按组计算 IoU，并输出 CSV/Markdown（Top-K、动态 outlier 列表、交集索引）。  
  - 输出：
    - `<layer>_stats.csv`：列 `channel`、`max_abs`（所有样本中该通道的最大 |activation|）、`coverage`（超阈样本占比）、`exceed_count`（超阈样本数）。
    - `<layer>_report.md`：
      - 样本数、动态阈值（mean+3std）；
      - 组 IoU 及交集索引；
      - **Top-K**：按 `max_abs` 最大的前 K 个通道，并列出各自 coverage（默认 K=20，见代码 `k=20`）；
      - 动态 outlier 索引：`max_abs > dyn_thr` 的通道编号。
  - 关键参数：`--num_samples --seq_len --layers --group_size --dtype --device_map --replace_complex_v1`。  
  - 用法：  
    ```
    python analyze_activation_outliers.py \
      --model_path <ckpt_or_repo> \
      --dataset wikitext \
      --num_samples 120 \
      --seq_len 256 \
      --layers 0 15 31 \
      --device cuda \
      --dtype bfloat16 \
      --output_dir out_activation_stats
    ```

- **analyze_token_outliers.py**  
  - 功能：按 token 统计 q_proj / gate_proj 输入激活的异常通道。每个 token 自算阈值（mean+3std，基于自身全部 channel），统计每个 channel 在多少 token 上超阈值的覆盖率；输出 CSV/Markdown（Top-K 覆盖率、高概率 outlier）。  
  - 数据源：`--dataset wikitext|c4`；如有本地缓存可用 `--data_dir`（自动识别 arrow/raw）。`--replace_complex_v1` 切换复数量化版本。  
  - 额外输出：`--dump_first_tokens N` 时，会为首条样本的前 N 个 token 生成逐 channel 激活直方图 PNG；图中红色虚线标记最大 10 个 channel 值，绿色虚线标记最小 10 个 channel 值。  
  - 输出：
    - `<layer>_token_stats.csv`：列 `channel, mean_abs, std_abs, coverage, exceed_count, avg_token_thr_global, std_token_thr_global`。
    - `<layer>_token_report.md`：总 token 数、阈值统计、Top-K 覆盖率列表、高概率 outlier 索引；若启用 `--dump_first_tokens`，记录直方图文件名。
    - `<layer>_first_tokens_hist.png`（可选）：首样本前 N token 的 |activation| 直方图并标注最小/最大 10 channel。  
  - 用法：  
    ```
    python analyze_token_outliers.py \
      --model_path <ckpt_or_repo> \
      --dataset wikitext \
      --num_samples 50 \
      --seq_len 256 \
      --layers 0 15 31 \
      --device cuda \
      --dtype bfloat16 \
      --coverage_threshold 0.10 \
      --topk 20 \
      --replace_complex_v1 \
      --dump_first_tokens 10 \
      --output_dir out_token_outliers
    ```

## 其他工具
- **batch_export_analyze.py**  
  - 较早的批量导出+复用分析脚本（使用 PhaseQuant V1），逻辑类似但未做行窗口精简。  
- **analyze_reuse_bit2_simple.py**  
  - 精简版 2-bit 复用（仅相同/全翻转），很少用。  
- **weight_stats.py**  
  - 列出模型全部参数的 shape/numel/dtype，写 CSV。列：`name, shape, numel, dtype, requires_grad`。用法：`python weight_stats.py --model_path <ckpt_or_repo> --output weights_stats.csv --dtype bfloat16 --device_map cpu`
- **download_data.py**  
  - 用于预先拉取数据到本地缓存（如 wikitext/c4），运行一次即可。

## 评测脚本
- **eval/eval_ppl.py**  
  - 功能：计算 Wikitext2 与 C4 的困惑度 (PPL)。可选先把 Linear 替换为 BitNet/ComplexPhase QAT，并转换为推理版。  
  - 关键参数：`--hf_path` 模型；`--seqlen`；`--replace_method bitnet|complex_phase_v1|v2|v3|v4`；`--skip_lm_head`；`--convert_model`；`--device/--cuda`；结果 JSON 保存到 `--output_dir`。  
  - 用法：
    ```
    python eval/eval_ppl.py \
      --hf_path <ckpt_or_repo> \
      --seqlen 2048 \
      --replace_method complex_phase_v1 \
      --skip_lm_head \
      --convert_model \
      --output_dir eval_out \
      --device cuda:0
    ```

- **eval/eval_task.py**  
  - 功能：调用 `lm-eval` 运行多任务基准（`--tasks` 逗号分隔），同样支持可选 QAT 替换与推理转换。输出 `make_table` 控制台表格，并可保存完整 JSON。  
  - 用法：
    ```
    python eval/eval_task.py \
      --hf_path <ckpt_or_repo> \
      --tasks wikitext,lambada_openai \
      --batch_size 1 \
      --ctx_size 2048 \
      --replace_method complex_phase_v1 \
      --skip_lm_head \
      --convert_model \
      --output_path eval_out/tasks.json
    ```

- **eval/eval_ppl.sh / eval/eval_task.sh**  
  - 简单的命令行示例/包装，填好路径后可直接运行，对应上面 Python 脚本参数。
