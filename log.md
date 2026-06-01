analyze_reuse.py 2026_01_18
# 全量
python analyze_reuse.py --csv U_qw_real.csv

# 仅看左上 128×128
python analyze_reuse.py --csv U_qw_real.csv --rows 128 --cols 128

# 把整个矩阵裁成 2×2 小块逐块统计
python analyze_reuse.py --csv U_qw_real.csv --block_rows 2 --block_cols 2

export_phase_v1_qw.py 2026_01_18
python export_phase_v1_qw.py \
  --model_path <模型路径或ID> \
  --layer_name model.layers.0.self_attn.q_proj \
  --device cpu \
  --vis_size 128 \
  --output_dir dumps

python export_phase_v1_qw.py \
  --model_path meta-llama/Llama-2-7b-hf \
  --layer_name model.layers.0.self_attn.q_proj \
  --device cpu \
  --vis_size -1 \
  --output_dir dumps

python export_phase_v1_qw.py \
  --model_path /root/autodl-tmp/checkpoints/PKULab1806/Fairy2i-W2 \
  --layer_name model.layers.0.mlp.gate_proj \
  --device cpu \
  --vis_size -1 \
  --output_dir dumps


python export_phase_v1_qw.py \
  --model_path /root/autodl-tmp/checkpoints/PKULab1806/Fairy2i-W2 \
  --layer_name model.layers.0.self_attn.q_proj \
  --device cpu \
  --vis_size -1 \
  --output_dir dumps_qproj
（后缀01csv）

analyze_reuse_bit2.py 2026_01_19
python analyze_reuse_bit2.py --csv dumps/U_code_bit2.csv --rows 128 --cols 128

python analyze_reuse_bit2.py \
  --csv dumps_qproj/U_code_bit2_01.csv \
  --rows 8 --cols 128 \
  --block_rows 8 --block_cols 128 \
  --dump_components \
  --output dumps_qproj/reuse_bit2_attn_01.md


python - <<'PY'
import pandas as pd
df = pd.read_csv("dumps/U_code_bit2.csv", header=None)
print(df.shape)  # (行数, 列数)
PY

splite_bit2.py 2026_01_20

python split_bit2.py \
  --csv dumps/U_code_bit2.csv \
  --out_prefix dumps/U_code_split

analyze_reuse_1bit.py 2026_01_20
python analyze_reuse_1bit.py \
  --csv dumps_qproj/U_code_qproj_split_bit1.csv \
  --rows -1 --cols -1 \
  --block_rows 8 --block_cols 128 \
  --output report_1bit_bit1_qproj_U.md

python analyze_reuse_1bit.py \
  --csv dumps_qproj/U_code_qproj_split_bit1.csv \
  --rows -1 --cols -1 \
  --block_rows 8  128 \
  --dump_components \
  --include_flip \
  --allow_oneoff \
  --output report_1bit_bit1_qproj_U.md

python analyze_reuse_1bit.py \
  --csv dumps_qproj_new/U_code_split_bit1.csv \
  --rows 8 --cols 128 \
  --block_rows 8 --block_cols 128 \
  --dump_components \
  --allow_oneoff \
  --output report_unionfind_oneoff.md

  python analyze_reuse_1bit.py \
  --csv dumps_qproj_new/U_code_split_bit1.csv \
  --rows 8 --cols 128 \
  --block_rows 8 --block_cols 128 \
  --dump_components \
  --base_oneoff \
  --output report_base_oneoff.md

analyze_actication_outliers.py 2026_01_22

python analyze_activation_outliers.py \
  --model_path /root/autodl-tmp/checkpoints/PKULab1806/Fairy2i-W2 \
  --dataset wikitext \
  --num_samples 200 \
  --seq_len 256 \
  --layers 0 15 31 \
  --threshold_abs 5.0 \
  --group_size 20 \
  --device_map auto \
  --dtype bfloat16 \
  --output_dir out_activation_stats_t5

python analyze_activation_outliers.py \
  --model_path /root/autodl-tmp/checkpoints/PKULab1806/Fairy2i-W2 \
  --dataset wikitext \
  --num_samples 120 \
  --seq_len 256 \
  --layers 0 15 31 \
  --threshold_abs 20.0 \
  --group_size 20 \
  --device_map auto \
  --dtype bfloat16 \
  --output_dir out_activation_stats

kv_cache_int8_fake.py 2026_02_06
python kv_cache_int8_fake.py \
  --model_path /root/autodl-tmp/checkpoints/PKULab1806/Fairy2i-W2 \
  --dtype bfloat16 \
  --device_map auto \
  --attn_impl flash_attention_2 \
  --replace_split_v2_two_stage \
  --layers $(seq 0 31) \
  --group_size 32 \
  --seq_len 128 \
  --max_new_tokens 8

PYTHONPATH=. python - <<'PY'
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("/root/autodl-tmp/checkpoints/PKULab1806/Fairy2i-W2", trust_remote_code=True)
print(tok.convert_ids_to_tokens([29871]))
PY

PYTHONPATH=. python simple_v2_generate.py \
  --model_path /root/autodl-tmp/checkpoints/PKULab1806/Fairy2i-W2 \
  --dtype bfloat16 --device_map auto --attn_impl flash_attention_2 \
  --layers $(seq 0 31) --prompt "你好，最近怎么样？" --max_new_tokens 16


ppl测评

基线（不打 fake 量化补丁，只用 complex_phase_v2 权重）

PYTHONPATH=. python - <<'PY'
import math, torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from eval.eval_utils import get_test_dataset
from model_module.qat_modules import replace_modules_for_qat, convert_to_inference_mode

model_path = "/root/autodl-tmp/checkpoints/PKULab1806/Fairy2i-W2"
device = "cuda:0"; seqlen = 2048

model = AutoModelForCausalLM.from_pretrained(
    model_path, torch_dtype=torch.bfloat16, device_map=device,
    attn_implementation="flash_attention_2", trust_remote_code=True)

replace_modules_for_qat(model, "complex_phase_v2", skip_lm_head=False)
convert_to_inference_mode(model)

tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
loss_fct = torch.nn.CrossEntropyLoss(reduction="sum").to(device)
testdata = get_test_dataset("wikitext2", tok, seqlen=seqlen)

model.eval()
acc_loss, count = 0.0, 0
for ids in tqdm(testdata):
    inp = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
    with torch.no_grad():
        logits = model(inp).logits[:, :-1, :]
    labels = inp[:, 1:].clone()
    labels[inp[:, :-1] == tok.eos_token_id] = -100
    loss = loss_fct(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
    acc_loss += loss.item()
    count += labels.numel() - (labels == -100).sum().item()

avg_loss = acc_loss / count / math.log(2)
ppl = 2 ** avg_loss
print(f"Baseline v2 PPL (wikitext2): {ppl:.4f}")
PY

fake‑int8 + complex_phase_v2_split_two_stage（wikitext2 PPL）


PYTHONPATH=. python - <<'PY'
import math, torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from eval.eval_utils import get_test_dataset
from kv_cache_int8_fake import patch_attn, patch_mlp
from model_module.qat_modules import replace_modules_for_qat, convert_to_inference_mode

model_path = "/root/autodl-tmp/checkpoints/PKULab1806/Fairy2i-W2"
device = "cuda:0"; seqlen = 2048; group_size = 32

# 1) 加载模型
model = AutoModelForCausalLM.from_pretrained(
    model_path, torch_dtype=torch.bfloat16, device_map=device,
    attn_implementation="flash_attention_2", trust_remote_code=True)

# 2) 权重替换 + 固化
replace_modules_for_qat(model, "complex_phase_v2_split_two_stage", skip_lm_head=False)
convert_to_inference_mode(model)

# 3) 打补丁（全层 fake int8 量化）
num_layers = model.config.num_hidden_layers
patch_attn(model, list(range(num_layers)), group_size)
patch_mlp(model, list(range(num_layers)), group_size)

# 4) 数据与 tokenizer
tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
loss_fct = torch.nn.CrossEntropyLoss(reduction="sum").to(device)
testdata = get_test_dataset("wikitext2", tok, seqlen=seqlen)

# 5) 计算 PPL
model.eval()
acc_loss, count = 0.0, 0
for ids in tqdm(testdata):
    inp = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
    with torch.no_grad():
        logits = model(inp).logits[:, :-1, :]
    labels = inp[:, 1:].clone()
    labels[inp[:, :-1] == tok.eos_token_id] = -100
    loss = loss_fct(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
    acc_loss += loss.item()
    count += labels.numel() - (labels == -100).sum().item()

avg_loss = acc_loss / count / math.log(2)
ppl = 2 ** avg_loss
print(f"Fake-int8 PPL (wikitext2): {ppl:.4f}")
PY

PYTHONPATH=. python eval_ppl.py \
  --hf_path /root/autodl-tmp/checkpoints/PKULab1806/Fairy2i-W2 \
  --seqlen 2048 \
  --device cuda:0 \
  --replace_method complex_phase_v2 \
  --convert_model \
  --skip_lm_head

PYTHONPATH=. python fake_int8_ppl.py

(base) root@autodl-container-a6274abec2-bdf47334:~/Fairy2i-W2# PYTHONPATH=. python - <<'PY'
import torch
from transformers import AutoModelForCausalLM
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

model_path = "/root/autodl-tmp/checkpoints/PKULab1806/Fairy2i-W2"
device = "cuda:0"

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    dtype=torch.bfloat16,              # 等价于 torch_dtype
    device_map=device,
    attn_implementation="flash_attention_2",
    trust_remote_code=True,
)

attn = model.model.layers[0].self_attn
dtype = next(attn.parameters()).dtype
hidden_size = model.config.hidden_size
num_heads = model.config.num_attention_heads
head_dim = hidden_size // num_heads

B, L = 1, 4
hidden_states = torch.randn(B, L, hidden_size, device=device, dtype=dtype)
position_ids = torch.arange(L, device=device).unsqueeze(0)

# 用独立的 RoPE 生成 cos/sin（不依赖 attn.rotary_emb）
rope = LlamaRotaryEmbedding(model.config)
dummy_q = torch.zeros(B, num_heads, L, head_dim, device=device, dtype=dtype)
cos, sin = rope(dummy_q, position_ids)

PYint("shapes:", [None if o is None else tuple(o.shape) for o in out])
Loading checkpoint shards: 100%|████████████████████████████████████████████████████████████████████████████| 3/3 [00:02<00:00,  1.01it/s]
`flash_attention_2` does not support `output_attentions=True` or `head_mask`. Please set your attention to `eager` if you want any of these features.
len(out): 2
shapes: [(1, 4, 4096), None]

PYTHONPATH=. python eval_ppl.py \
  --hf_path /root/autodl-tmp/checkpoints/PKULab1806/Fairy2i-W2 \
  --seqlen 2048 \
  --device cuda:0 \
  --replace_method complex_phase_v2 \
  --convert_model

6.478954821465994(baseline)
6.6293(二级量化)
6.9027(KV int4)
57 71 
{'wikitext2': 6.478954821465994, 'c4': 7.853865554624617, 'avg_ppl': 7.1664101880453055}
Avg PPL: 7.1664101880453055(baseline)
{'wikitext2': 6.719912752343747, 'c4': 8.096796387506169, 'avg_ppl': 7.408354569924958}
Avg PPL: 7.4084(group:16 KV int4)
{'wikitext2': 6.795617032185383, 'c4': 8.17995155428589, 'avg_ppl': 7.487784293235636}
Avg PPL: 7.4878(group:32 KV int4)
{'wikitext2': 6.8741400716061225, 'c4': 8.260227727988253, 'avg_ppl': 7.567183899797188}
Avg PPL: 7.5672(group:64 KV int 4)
{'wikitext2': 6.991462426643905, 'c4': 8.391325236928735, 'avg_ppl': 7.6913938317863195}
Avg PPL: 7.6914(group:128 KV int4)
{'wikitext2': 7.0355953934504285, 'c4': 8.446863934940357, 'avg_ppl': 7.741229664195393}
Avg PPL: 7.7412(group:256 KV int4)

{'wikitext2': 6.731134178858962, 'c4': 8.099426809464523, 'avg_ppl': 7.415280494161743}
Avg PPL: 7.4153(group:16 KV int4)
{'wikitext2': 6.8046937919066375, 'c4': 8.182416602174225, 'avg_ppl': 7.493555197040431}
Avg PPL: 7.4936(group:32 KV int4)'wikitext2': 7.095887738850974

{'wikitext2': 6.987464092419024, 'c4': 8.395350263073897, 'avg_ppl': 7.691407177746461}
Avg PPL: 7.6914(group:128 KV int4)

Fake-int8 PPL (wikitext2): 8.6132(group:32 layer:31 scheme:2)
Fake-int8 PPL (wikitext2): 7.9287(group:32 layer:0 scheme:2)
Fake-int8 PPL (wikitext2): 16.3034(group:32 layer:0 scheme:1)
Fake-int8 PPL (wikitext2): 8.6132(group:32 layer:31 scheme:1)

16 iter
Fake-int8 PPL (wikitext2): 6.9397
Fake-int8 PPL (wikitext2): 10.2409(group:32 layer:0 scheme:1)
Fake-int8 PPL (wikitext2): 8.2158(group:32 layer:31 scheme:1)
Fake-int8 PPL (wikitext2): 7.5853(group:32 layer:0 scheme:2)
Fake-int8 PPL (wikitext2): 7.7472(group:32 layer:31 scheme:2)

Fake-int8 PPL (wikitext2): 7.5853
Fake-int8 PPL (wikitext2): 15889.1892

Fake-int8 PPL (wikitext2): 7.4990
Fake-int8 PPL (wikitext2): 15.9970
Fake-int8 PPL (wikitext2): 1181.9782
(base) root@autodl-container-a6274abec2-bdf47334:~/Fairy2i-W2# conda list
# packages in environment at /root/miniconda3:
#
# Name                    Version                   Build  Channel
_libgcc_mutex             0.1                        main    defaults
_openmp_mutex             5.1                       1_gnu    defaults
absl-py                   2.1.0                    pypi_0    pypi
accelerate                1.12.0                   pypi_0    pypi
aiohappyeyeballs          2.6.1                    pypi_0    pypi
aiohttp                   3.13.3                   pypi_0    pypi
aiosignal                 1.4.0                    pypi_0    pypi
anaconda-anon-usage       0.4.4           py312hfc0e8ea_100    defaults
annotated-types           0.7.0                    pypi_0    pypi
anyio                     4.6.2.post1              pypi_0    pypi
archspec                  0.2.3              pyhd3eb1b0_0    defaults
argon2-cffi               23.1.0                   pypi_0    pypi
argon2-cffi-bindings      21.2.0                   pypi_0    pypi
arrow                     1.3.0                    pypi_0    pypi
asttokens                 2.4.1                    pypi_0    pypi
async-lru                 2.0.4                    pypi_0    pypi
attrs                     24.2.0                   pypi_0    pypi
babel                     2.16.0                   pypi_0    pypi
beautifulsoup4            4.12.3                   pypi_0    pypi
bleach                    6.2.0                    pypi_0    pypi
boltons                   23.0.0          py312h06a4308_0    defaults
brotli-python             1.0.9           py312h6a678d5_8    defaults
bzip2                     1.0.8                h5eee18b_6    defaults
c-ares                    1.19.1               h5eee18b_0    defaults
ca-certificates           2024.3.11            h06a4308_0    defaults
certifi                   2024.2.2        py312h06a4308_0    defaults
cffi                      1.16.0          py312h5eee18b_1    defaults
chardet                   5.2.0                    pypi_0    pypi
charset-normalizer        2.0.4              pyhd3eb1b0_0    defaults
click                     8.3.1                    pypi_0    pypi
colorama                  0.4.6                    pypi_0    pypi
comm                      0.2.2                    pypi_0    pypi
conda                     24.4.0          py312h06a4308_0    defaults
conda-content-trust       0.2.0           py312h06a4308_1    defaults
conda-libmamba-solver     24.1.0             pyhd3eb1b0_0    defaults
conda-package-handling    2.2.0           py312h06a4308_1    defaults
conda-package-streaming   0.9.0           py312h06a4308_0    defaults
contourpy                 1.3.1                    pypi_0    pypi
cryptography              42.0.5          py312hdda0065_1    defaults
cycler                    0.12.1                   pypi_0    pypi
dataproperty              1.1.0                    pypi_0    pypi
datasets                  4.4.2                    pypi_0    pypi
debugpy                   1.8.9                    pypi_0    pypi
decorator                 5.1.1                    pypi_0    pypi
defusedxml                0.7.1                    pypi_0    pypi
dill                      0.4.0                    pypi_0    pypi
distro                    1.9.0           py312h06a4308_0    defaults
einops                    0.8.1                    pypi_0    pypi
evaluate                  0.4.6                    pypi_0    pypi
executing                 2.1.0                    pypi_0    pypi
expat                     2.6.2                h6a678d5_0    defaults
fastjsonschema            2.20.0                   pypi_0    pypi
filelock                  3.16.1                   pypi_0    pypi
flash-attn                2.8.3                    pypi_0    pypi
fmt                       9.1.0                hdb19cb5_1    defaults
fonttools                 4.55.0                   pypi_0    pypi
fqdn                      1.5.1                    pypi_0    pypi
frozenlist                1.8.0                    pypi_0    pypi
fsspec                    2024.10.0                pypi_0    pypi
grpcio                    1.68.0                   pypi_0    pypi
h11                       0.14.0                   pypi_0    pypi
hf-xet                    1.2.0                    pypi_0    pypi
httpcore                  1.0.7                    pypi_0    pypi
httpx                     0.27.2                   pypi_0    pypi
huggingface-hub           0.36.0                   pypi_0    pypi
icu                       73.1                 h6a678d5_0    defaults
idna                      3.7             py312h06a4308_0    defaults
ipykernel                 6.29.5                   pypi_0    pypi
ipython                   8.29.0                   pypi_0    pypi
ipywidgets                8.1.5                    pypi_0    pypi
isoduration               20.11.0                  pypi_0    pypi
jedi                      0.19.2                   pypi_0    pypi
jinja2                    3.1.4                    pypi_0    pypi
jiter                     0.12.0                   pypi_0    pypi
joblib                    1.5.3                    pypi_0    pypi
json5                     0.9.28                   pypi_0    pypi
jsonlines                 4.0.0                    pypi_0    pypi
jsonpatch                 1.33            py312h06a4308_1    defaults
jsonpointer               2.1                pyhd3eb1b0_0    defaults
jsonschema                4.23.0                   pypi_0    pypi
jsonschema-specifications 2024.10.1                pypi_0    pypi
jupyter-client            8.6.3                    pypi_0    pypi
jupyter-core              5.7.2                    pypi_0    pypi
jupyter-events            0.10.0                   pypi_0    pypi
jupyter-lsp               2.2.5                    pypi_0    pypi
jupyter-server            2.14.2                   pypi_0    pypi
jupyter-server-terminals  0.5.3                    pypi_0    pypi
jupyterlab                4.3.1                    pypi_0    pypi
jupyterlab-language-pack-zh-cn 4.2.post3                pypi_0    pypi
jupyterlab-pygments       0.3.0                    pypi_0    pypi
jupyterlab-server         2.27.3                   pypi_0    pypi
jupyterlab-widgets        3.0.13                   pypi_0    pypi
kiwisolver                1.4.7                    pypi_0    pypi
krb5                      1.20.1               h143b758_1    defaults
ld_impl_linux-64          2.38                 h1181459_1    defaults
libarchive                3.6.2                h6ac8c49_3    defaults
libcurl                   8.7.1                h251f7ec_0    defaults
libedit                   3.1.20230828         h5eee18b_0    defaults
libev                     4.33                 h7f8727e_1    defaults
libffi                    3.4.4                h6a678d5_1    defaults
libgcc-ng                 11.2.0               h1234567_1    defaults
libgomp                   11.2.0               h1234567_1    defaults
libmamba                  1.5.8                hfe524e5_2    defaults
libmambapy                1.5.8           py312h2dafd23_2    defaults
libnghttp2                1.57.0               h2d74bed_0    defaults
libsolv                   0.7.24               he621ea3_1    defaults
libssh2                   1.11.0               h251f7ec_0    defaults
libstdcxx-ng              11.2.0               h1234567_1    defaults
libuuid                   1.41.5               h5eee18b_0    defaults
libxml2                   2.10.4               hfdd30dd_2    defaults
lm-eval                   0.3.0                    pypi_0    pypi
lxml                      6.0.2                    pypi_0    pypi
lz4-c                     1.9.4                h6a678d5_1    defaults
markdown                  3.7                      pypi_0    pypi
markupsafe                3.0.2                    pypi_0    pypi
matplotlib                3.9.2                    pypi_0    pypi
matplotlib-inline         0.1.7                    pypi_0    pypi
mbstrdecoder              1.1.4                    pypi_0    pypi
menuinst                  2.0.2           py312h06a4308_1    defaults
mistune                   3.0.2                    pypi_0    pypi
modelscope                1.33.0                   pypi_0    pypi
more-itertools            10.8.0                   pypi_0    pypi
mpmath                    1.3.0                    pypi_0    pypi
multidict                 6.7.0                    pypi_0    pypi
multiprocess              0.70.18                  pypi_0    pypi
nbclient                  0.10.0                   pypi_0    pypi
nbconvert                 7.16.4                   pypi_0    pypi
nbformat                  5.10.4                   pypi_0    pypi
ncurses                   6.4                  h6a678d5_0    defaults
nest-asyncio              1.6.0                    pypi_0    pypi
networkx                  3.4.2                    pypi_0    pypi
nltk                      3.9.2                    pypi_0    pypi
notebook-shim             0.2.4                    pypi_0    pypi
numexpr                   2.14.1                   pypi_0    pypi
numpy                     2.1.3                    pypi_0    pypi
nvidia-cublas-cu12        12.4.5.8                 pypi_0    pypi
nvidia-cuda-cupti-cu12    12.4.127                 pypi_0    pypi
nvidia-cuda-nvrtc-cu12    12.4.127                 pypi_0    pypi
nvidia-cuda-runtime-cu12  12.4.127                 pypi_0    pypi
nvidia-cudnn-cu12         9.1.0.70                 pypi_0    pypi
nvidia-cufft-cu12         11.2.1.3                 pypi_0    pypi
nvidia-curand-cu12        10.3.5.147               pypi_0    pypi
nvidia-cusolver-cu12      11.6.1.9                 pypi_0    pypi
nvidia-cusparse-cu12      12.3.1.170               pypi_0    pypi
nvidia-nccl-cu12          2.21.5                   pypi_0    pypi
nvidia-nvjitlink-cu12     12.4.127                 pypi_0    pypi
nvidia-nvtx-cu12          12.4.127                 pypi_0    pypi
openai                    2.15.0                   pypi_0    pypi
openssl                   3.0.13               h7f8727e_1    defaults
overrides                 7.7.0                    pypi_0    pypi
packaging                 23.2            py312h06a4308_0    defaults
pandas                    2.3.3                    pypi_0    pypi
pandocfilters             1.5.1                    pypi_0    pypi
parso                     0.8.4                    pypi_0    pypi
pathvalidate              3.3.1                    pypi_0    pypi
pcre2                     10.42                hebb0a14_1    defaults
peft                      0.18.1                   pypi_0    pypi
pexpect                   4.9.0                    pypi_0    pypi
pillow                    11.0.0                   pypi_0    pypi
pip                       24.0            py312h06a4308_0    defaults
platformdirs              3.10.0          py312h06a4308_0    defaults
pluggy                    1.0.0           py312h06a4308_1    defaults
portalocker               3.2.0                    pypi_0    pypi
prometheus-client         0.21.0                   pypi_0    pypi
prompt-toolkit            3.0.48                   pypi_0    pypi
propcache                 0.4.1                    pypi_0    pypi
protobuf                  5.28.3                   pypi_0    pypi
psutil                    6.1.0                    pypi_0    pypi
ptyprocess                0.7.0                    pypi_0    pypi
pure-eval                 0.2.3                    pypi_0    pypi
pyarrow                   22.0.0                   pypi_0    pypi
pybind11                  3.0.1                    pypi_0    pypi
pybind11-abi              5                    hd3eb1b0_0    defaults
pycosat                   0.6.6           py312h5eee18b_1    defaults
pycountry                 24.6.1                   pypi_0    pypi
pycparser                 2.21               pyhd3eb1b0_0    defaults
pydantic                  2.12.5                   pypi_0    pypi
pydantic-core             2.41.5                   pypi_0    pypi
pygments                  2.18.0                   pypi_0    pypi
pyparsing                 3.2.0                    pypi_0    pypi
pysocks                   1.7.1           py312h06a4308_0    defaults
pytablewriter             1.2.1                    pypi_0    pypi
python                    3.12.3               h996f2a0_1    defaults
python-dateutil           2.9.0.post0              pypi_0    pypi
python-json-logger        2.0.7                    pypi_0    pypi
pytz                      2025.2                   pypi_0    pypi
pyyaml                    6.0.2                    pypi_0    pypi
pyzmq                     26.2.0                   pypi_0    pypi
readline                  8.2                  h5eee18b_0    defaults
referencing               0.35.1                   pypi_0    pypi
regex                     2025.11.3                pypi_0    pypi
reproc                    14.2.4               h6a678d5_2    defaults
reproc-cpp                14.2.4               h6a678d5_2    defaults
requests                  2.32.5                   pypi_0    pypi
rfc3339-validator         0.1.4                    pypi_0    pypi
rfc3986-validator         0.1.1                    pypi_0    pypi
rouge-score               0.1.2                    pypi_0    pypi
rpds-py                   0.21.0                   pypi_0    pypi
ruamel.yaml               0.17.21         py312h5eee18b_0    defaults
sacrebleu                 1.5.0                    pypi_0    pypi
safetensors               0.7.0                    pypi_0    pypi
scikit-learn              1.8.0                    pypi_0    pypi
scipy                     1.17.0                   pypi_0    pypi
seaborn                   0.13.2                   pypi_0    pypi
send2trash                1.8.3                    pypi_0    pypi
setuptools                69.5.1          py312h06a4308_0    defaults
six                       1.16.0                   pypi_0    pypi
sniffio                   1.3.1                    pypi_0    pypi
soupsieve                 2.6                      pypi_0    pypi
sqlite                    3.45.3               h5eee18b_0    defaults
sqlitedict                2.1.0                    pypi_0    pypi
stack-data                0.6.3                    pypi_0    pypi
supervisor                4.2.5                    pypi_0    pypi
sympy                     1.13.1                   pypi_0    pypi
tabledata                 1.3.4                    pypi_0    pypi
tabulate                  0.9.0                    pypi_0    pypi
tcolorpy                  0.1.7                    pypi_0    pypi
tensorboard               2.18.0                   pypi_0    pypi
tensorboard-data-server   0.7.2                    pypi_0    pypi
terminado                 0.18.1                   pypi_0    pypi
threadpoolctl             3.6.0                    pypi_0    pypi
tinycss2                  1.4.0                    pypi_0    pypi
tk                        8.6.14               h39e8969_0    defaults
tokenizers                0.22.2                   pypi_0    pypi
torch                     2.5.1+cu124              pypi_0    pypi
torchvision               0.20.1+cu124             pypi_0    pypi
tornado                   6.4.2                    pypi_0    pypi
tqdm                      4.67.1                   pypi_0    pypi
tqdm-multiprocess         0.0.11                   pypi_0    pypi
traitlets                 5.14.3                   pypi_0    pypi
transformers              4.57.5                   pypi_0    pypi
triton                    3.1.0                    pypi_0    pypi
truststore                0.8.0           py312h06a4308_0    defaults
typepy                    1.3.4                    pypi_0    pypi
types-python-dateutil     2.9.0.20241003           pypi_0    pypi
typing-extensions         4.15.0                   pypi_0    pypi
typing-inspection         0.4.2                    pypi_0    pypi
tzdata                    2025.3                   pypi_0    pypi
uri-template              1.3.0                    pypi_0    pypi
urllib3                   2.1.0           py312h06a4308_1    defaults
wcwidth                   0.2.13                   pypi_0    pypi
webcolors                 24.11.1                  pypi_0    pypi
webencodings              0.5.1                    pypi_0    pypi
websocket-client          1.8.0                    pypi_0    pypi
werkzeug                  3.1.3                    pypi_0    pypi
wheel                     0.43.0          py312h06a4308_0    defaults
widgetsnbextension        4.0.13                   pypi_0    pypi
word2number               1.1                      pypi_0    pypi
xxhash                    3.6.0                    pypi_0    pypi
xz                        5.4.6                h5eee18b_1    defaults
yaml-cpp                  0.8.0                h6a678d5_1    defaults
yarl                      1.22.0                   pypi_0    pypi
zlib                      1.2.13               h5eee18b_1    defaults
zstandard                 0.22.0          py312h2c38b39_0    defaults
zstd                      1.5.5                hc292b87_2    defaults

group:16
|    Task     |Version| Metric |Value |   |Stderr|
|-------------|------:|--------|-----:|---|-----:|
|arc_easy     |      0|acc     |0.7189|±  |0.0092|
|             |       |acc_norm|0.6890|±  |0.0095|
|arc_challenge|      0|acc     |0.3874|±  |0.0142|
|             |       |acc_norm|0.4189|±  |0.0144|
|hellaswag    |      0|acc     |0.5283|±  |0.0050|
|             |       |acc_norm|0.7133|±  |0.0045|
|piqa         |      0|acc     |0.7465|±  |0.0102|
|             |       |acc_norm|0.7503|±  |0.0101|
|winogrande   |      0|acc     |0.6614|±  |0.0133|

group:32
|    Task     |Version| Metric |Value |   |Stderr|
|-------------|------:|--------|-----:|---|-----:|
|arc_easy     |      0|acc     |0.7226|±  |0.0092|
|             |       |acc_norm|0.6919|±  |0.0095|
|arc_challenge|      0|acc     |0.3848|±  |0.0142|
|             |       |acc_norm|0.4147|±  |0.0144|
|hellaswag    |      0|acc     |0.5259|±  |0.0050|
|             |       |acc_norm|0.7154|±  |0.0045|
|piqa         |      0|acc     |0.7470|±  |0.0101|
|             |       |acc_norm|0.7557|±  |0.0100|
|winogrande   |      0|acc     |0.6756|±  |0.0132|


baseline
|    Task     |Version| Metric |Value |   |Stderr|
|-------------|------:|--------|-----:|---|-----:|
|arc_easy     |      0|acc     |0.7273|±  |0.0091|
|             |       |acc_norm|0.6991|±  |0.0094|
|arc_challenge|      0|acc     |0.4002|±  |0.0143|
|             |       |acc_norm|0.4275|±  |0.0145|
|hellaswag    |      0|acc     |0.5340|±  |0.0050|
|             |       |acc_norm|0.7286|±  |0.0044|
|boolq        |      1|acc     |0.7272|±  |0.0078|
|openbookqa   |      0|acc     |0.3020|±  |0.0206|
|             |       |acc_norm|0.4000|±  |0.0219|
|piqa         |      0|acc     |0.7590|±  |0.0100|
|             |       |acc_norm|0.7693|±  |0.0098|
|winogrande   |      0|acc     |0.6756|±  |0.0132|

PYTHONPATH=. python eval_task.py \
  --hf_path /root/autodl-tmp/checkpoints/PKULab1806/Fairy2i-W2 \
  --batch_size 8 \
  --tasks arc_easy,arc_challenge,hellaswag,boolq,openbookqa,piqa,winogrande \
  --output_path results/tasks/fairy2i_task_results.json \
  --num_fewshot 0 \
  --replace_method complex_phase_v2 \
  --cuda 0 \
  --ctx_size 2048
