## Layer 数据流与精度（以 `kv_cache_int8_full.py` + PhaseQuant V1 为例）

> 默认加载 dtype = bfloat16（`--dtype` 可改），未使用额外 int8 GEMM 内核；KV cache 与示意的激活量化按 int8 存储，scale 优先 fp8（环境不支持则回退 fp16）。

### 数据流概览（单层，prefill/每步 decode 相同）
```
input_ids
  ↓ embedding (bf16)
  ↓ LayerNorm (bf16)
  ↓ x (bf16)
  ┌──────── Self-Attention ────────┐
  │ q_proj (bf16 GEMM, PhaseQuant权重/bf16) → Q (bf16)
  │ k_proj (bf16 GEMM) → K (bf16) ─┐
  │ v_proj (bf16 GEMM) → V (bf16) ─┘  KV写入: 量化为 int8+scale(fp8/16)
  │ 解码时 KV 读出: int8+scale → 解量化 bf16
  │ Q,K,V → attn score/softmax (bf16) → context (bf16)
  │ context → o_proj (bf16 GEMM) → attn_out (bf16)
  └─────────────────────────────────┘
  ↓ residual add (bf16)
  ┌─────────── MLP ───────────┐
  │ gate_proj / up_proj (bf16 GEMM) → gate/up (bf16)
  │ SiLU 等激活 → mul → hidden (bf16)
  │ down_proj (bf16 GEMM) → mlp_out (bf16)
  └────────────────────────────┘
  ↓ residual add (bf16)
  → 下一层 / logits
```

### 前置
- **权重加载**：bf16（或传入的 dtype）。经过 PhaseQuant V1 变换，但存储 dtype 不变（bf16）。
- **Embed & LN**：输入/输出均 bf16。

### Self-Attention
| 模块 | 输入 | 计算 | 输出/存储 |
| --- | --- | --- | --- |
| q_proj / k_proj / v_proj (Linear, PhaseQuant V1 权重) | bf16 激活 | GEMM 浮点（bf16） | bf16 Q/K/V |
| KV cache 写入 | K、V bf16 | 量化：按 token×head、32-channel 分组，对称 int8，scale fp8/（无 fp8 则 fp16） | 存储 int8 + scale |
| KV cache 读出 | int8 + scale | 解量化 -> bf16 | bf16 K/V |
| Attention 打分 / softmax | Q bf16，K bf16 | bf16 | bf16 |
| 加权求和 | bf16 | bf16 | bf16 |
| o_proj (Linear, PhaseQuant V1) | bf16 | GEMM bf16 | bf16 |

### MLP
| 模块 | 输入 | 计算 | 输出 |
| --- | --- | --- | --- |
| gate_proj / up_proj (Linear, PhaseQuant V1) | bf16 | GEMM bf16 | bf16 |
| 激活函数 (SiLU 等) | bf16 | bf16 | bf16 |
| down_proj (Linear, PhaseQuant V1) | bf16 | GEMM bf16 | bf16 |

### 残差 &归一化
- 残差加法、LayerNorm：bf16。

### KV 与激活量化要点
- **KV cache**：唯一实际生效的 int8 存储；每 32 通道一 scale，scale 尽量 fp8，缺省回退 fp16。使用前解量化到 bf16。
- **激活量化（示意）**：代码里量化/解量化后仍用浮点 GEMM，当前没有接 int8 GEMM 算子，因此计算路径仍是浮点；要真 int8 计算需替换 Linear 内核。

### 生成解码
- Prefill：整句一次前向，得到 logits 和 KV（写入时量化）。
- Decode：逐 token 解码；每步解量化 KV、前向计算、再量化新 KV；logits/采样在 bf16。

### 精度小结
- 计算精度：主干算子（GEMM/softmax/非线性/残差/LN）= 加载 dtype（默认 bf16）。
- 权重量化：数值经 PhaseQuant V1 处理但存/算 dtype 不变（bf16）。
- KV 存储：int8 + fp8(scale)（无 fp8 则 fp16），使用时转回 bf16。
- 激活：存/算 bf16（示意量化后也解量化再算）。要上真 int8 计算需接入支持 int8 输入的 Linear 内核。 
