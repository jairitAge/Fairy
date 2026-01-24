# 文件功能

## 权重量化/导出
- **export_phase_v1_qw.py**  
  - 功能：将实值权重拆分为 U/W 的实部/虚部，按 PhaseQuant V1 量化，导出原始 ±1/0 代码与 2-bit 编码（bit1=轴 0/1，bit0=符号 0/1），以及量化后的实/虚权重和可视化组合 CSV。  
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
  - 用法：`python split_bit2.py --csv dumps/U_code_bit2.csv --out_prefix dumps/U_code_split`

## 复用检测
- **analyze_reuse_bit2.py**  
  - 功能：对 2-bit 编码矩阵计算行/列的可复用关系（相同 / 全局符号翻转 / 按轴翻转），支持分块、Markdown 输出、并查集组件。  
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
  - 用法：`python summarize_reuse_blocks.py --root dumps_reuse_blocks --output reuse_summary.md`

## 激活异常值分析
- **analyze_activation_outliers.py**  
  - 功能：对指定层的 q_proj / gate_proj 输入激活做样本级 outlier 分析。默认将 Linear 替换为 complex_phase_v1（跳过 lm_head），用 mean+3std 动态阈值；按组计算 IoU，并输出 CSV/Markdown（Top-K、动态 outlier 列表、交集索引）。  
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
  - 数据源：`--dataset wikitext|c4`（当前默认在线加载）；`--replace_complex_v1` 可切换到复杂量化版本。  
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
      --output_dir out_token_outliers
    ```

## 其他工具
- **batch_export_analyze.py**  
  - 较早的批量导出+复用分析脚本（使用 PhaseQuant V1），逻辑类似但未做行窗口精简。  
- **analyze_reuse_bit2_simple.py**  
  - 精简版 2-bit 复用（仅相同/全翻转），很少用。  
- **weight_stats.py**  
  - 列出模型全部参数的 shape/numel/dtype，写 CSV。用法：`python weight_stats.py --model_path <ckpt_or_repo> --output weights_stats.csv --dtype bfloat16 --device_map cpu`
- **download_data.py**  
  - 用于预先拉取数据到本地缓存（如 wikitext/c4），运行一次即可。


