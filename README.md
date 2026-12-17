# CS336 Assignment 1

## 修改的文件

本项目基于 CS336 Assignment 1 的初始框架，在 `cs336_basics/` 目录下完成了全部核心实现，并在根目录新增了训练与评测入口脚本。具体修改如下：

### 一、核心实现（`cs336_basics/`）

| 文件 | 修改内容 |
|---|---|
| `cs336_basics/bpe_trainer.py` | 实现 BPE 训练器：预分词、pair 频率统计、合并规则生成、词表构建 |
| `cs336_basics/tokenizer.py` | 实现 `Tokenizer` 类：`encode` / `decode` / `encode_iterable`，支持 `<\|endoftext\|>` 特殊 token |
| `cs336_basics/training.py` | 实现 `cross_entropy`、`AdamW`、`clip_grad_norm_`、`get_lr_cosine_schedule`、`save_checkpoint`、`load_checkpoint` |
| `cs336_basics/data.py` | 实现 `get_batch`：从一维 token ID 数组随机采样 `(x, y)` batch，返回 `torch.long` tensor |
| `cs336_basics/transformer/module.py` | 实现 `Linear`、`Embedding`、`RMSNorm`、`SwiGLU`、`RoPE`、`MultiHeadSelfAttention`、`TransformerBlock`、`TransformerLM`、`scaled_dot_product_attention`、`silu` |

### 二、训练与评测脚本（根目录新增）

| 文件 | 修改内容 |
|---|---|
| `train_tinystories.py` | 训练入口：加载 `.npy` 数据，构建 `TransformerLM` 与 `AdamW`，运行 40,000 步 warmup + cosine 训练，定期验证并保存 checkpoint |
| `bpe_npy.py` | 数据编码脚本：加载 `vocab.pkl` / `merges.pkl`，将 TinyStories 训练集与验证集编码为 `tokenids_tinys_train.npy` / `tokenids_tinys_valid.npy` |
| `test_perplexity.py` | 评测脚本：加载 `checkpoint_final.pt`，在验证集上计算 loss 与 perplexity |
| `text.py` | 生成脚本：加载模型与分词器，使用 Top-p 采样生成 TinyStories 风格文本 |

### 三、辅助与记录文件

| 文件 | 修改内容 |
|---|---|
| `cs336_basics/run_tinystories_bpe.py` | TinyStories BPE 训练运行脚本，生成 `vocab.pkl` 与 `merges.pkl` |
| `cs336_basics/run_tinystories_bpe_results.txt` | BPE 训练结果记录 |
| `cs336_basics/pretokenization_example.py` | 预分词示例（课程提供，未改动或仅作参考） |
| `adapters.py` | 测试接口 |


### 四、未修改的文件

`cs336_basics/__init__.py`、`test_*.py` 等课程框架文件保持原样，未作改动。

### 说明

- 所有 `cs336_basics/` 下的实现均通过课程提供的 pytest 测试。
- 训练与评测脚本位于仓库根目录，依赖 `data/` 下的 `.npy` 文件（未提交，由 `bpe_npy.py` 生成）。
- 模型 checkpoint 未提交，训练结果见本 README 的“实验结果”部分。
