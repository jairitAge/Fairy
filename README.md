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

- **analyze_reuse_1bit.py**  
  - 功能：对 1-bit 矩阵（0/1）统计复用。可选：  
    - `--include_flip`：允许全翻转视为可复用。  
    - `--allow_oneoff`：Hamming<=1 也算匹配（并查集方式）。  
    - `--base_oneoff`：以基准向量贪心分组，仅允许与基准 Hamming<=1。  
  - 输出（Markdown）：
    - 每块/全矩阵：`pairs`（配对数）、`identical`、`flipped`、`total_reuse`、`component_reuse`、`component_reuse_extra（只需要看这个，相当于复用率）`、`total_nodes`；百分比已计算。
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


