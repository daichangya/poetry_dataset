# 诗词小模型训练包 - Mac (Apple Silicon) 版

你的 Mac Air 是 M 系列芯片 + 16GB 内存,本地跑 1.5B 模型的 LoRA 微调完全可行,用苹果官方的 **MLX** 框架就行,不需要 NVIDIA 显卡,也不需要租云。

## 文件夹内容

| 文件 | 说明 |
|---|---|
| `mlx_data/train.jsonl` | 训练集,19594 条,MLX-LM 要求的聊天格式 |
| `mlx_data/valid.jsonl` | 验证集,1032 条 |
| `mlx_data/test.jsonl` | MLX-LM 硬性要求要有这个文件,内容同验证集 |
| `convert_to_mlx.py` | 数据格式转换脚本源码(已经跑过了,数据已经转好) |
| `pingze_check.py` | 格律粗校验小工具 |

---

## 第一步:安装环境

打开终端(Terminal),用 conda 建一个干净的环境(建议单独建一个,不要装在 base 环境里):

```bash
conda create -n poetry python=3.10 -y
conda activate poetry
pip install mlx-lm
```

`mlx-lm` 是苹果官方维护的库,专门用来在 Apple Silicon 上跑大模型推理和微调,装好这一个包就够用了。它是纯 pip 包,conda 环境下用 pip 装完全没问题,不需要额外找 conda 源。

> 之后每次开新终端要跑训练/推理命令,记得先 `conda activate poetry` 激活环境。

## 第二步:把这个文件夹拷到本地

把我给你的压缩包解压,放到一个你方便找到的目录,比如 `~/poetry_project/`。之后的命令都假设你在这个目录下执行(用 `cd` 进去)。

## 底座模型选择:Qwen2.5-1.5B 还是 Qwen3-1.7B?

**推荐用 Qwen3-1.7B**,它是更新一代的模型,同等体积下能力明显强于 Qwen2.5-1.5B(官方数据显示 Qwen3-1.7B 基座模型的表现接近 Qwen2.5-3B 级别)。本文件夹里的训练数据已经处理成适配 Qwen3 的格式(每条指令末尾自动加了 `/no_think` 标记,关闭 Qwen3 的"思考模式",让它直接输出诗词、不做无关的推理过程)。

如果坚持用 Qwen2.5-1.5B 也完全没问题,把下面命令里的 `--hf-path`/`--model` 换成 `Qwen/Qwen2.5-1.5B-Instruct` 即可,不影响训练数据(多出来的 `/no_think` 对 Qwen2.5 没有特殊含义,模型会当成普通文本忽略,不影响效果)。

## 第三步:下载底座模型并转换为 MLX 格式(Qwen3 版)

```bash
mlx_lm.convert --hf-path Qwen/Qwen3-1.7B -q --mlx-path ./qwen3-1.7b-mlx
```

- `--hf-path` 指定从 Hugging Face 下载的模型
- `-q` 表示量化成 4bit,能显著降低内存占用,16GB 内存跑 1.5B 模型量化后完全没压力
- 第一次运行会自动下载模型权重(约 3GB),需要联网,国内网络如果连不上 Hugging Face,可以在命令前加一行:

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

## 第四步:开始 LoRA 微调

```bash
mlx_lm.lora \
  --model ./qwen3-1.7b-mlx \
  --train \
  --data ./mlx_data \
  --iters 2500 \
  --batch-size 2 \
  --num-layers 8 \
  --learning-rate 2e-4 \
  --adapter-path ./adapters \
  --save-every 500 \
  --steps-per-eval 250
```

参数说明:

| 参数 | 作用 | 调整建议 |
|---|---|---|
| `--iters` | 训练步数 | 1000 步大概能过一遍数据集的 1~2 个 epoch,想训久一点可以调大,比如 2000 |
| `--batch-size` | 批大小 | 16GB 内存建议从 2 开始,如果不报内存错误可以试试调到 4 |
| `--num-layers` | LoRA 作用的层数 | 8 是一个比较均衡的默认值,层数越多效果可能越好但越慢 |
| `--adapter-path` | LoRA 权重保存位置 | 训练完这个文件夹里就是你的"诗词能力"增量权重 |

**关于训练时间**:M1/M2 16GB 跑 1.5B 模型 LoRA,大概每秒能处理几个 iteration,1000 iters 预计 20 分钟到 1 小时左右(具体看芯片型号和当时电脑负载),不会像 CPU 训练那样慢到不可用。

**如果内存报错(内存不够)**:把 `--batch-size` 降到 1,或者把 `--num-layers` 降到 4。

## 第五步:测试效果

```bash
mlx_lm.generate \
  --model ./qwen3-1.7b-mlx \
  --adapter-path ./adapters \
  --prompt "请以'秋思'为主题,写一首七言绝句 /no_think" \
  --max-tokens 200
```

看输出效果如何,不满意可以调整第四步的参数重新训练(比如加大 iters)。

> **注意**:测试时提示词末尾记得也带上 `/no_think`,和训练数据保持一致,这样模型才会直接给结果,不会输出思考过程。如果发现输出前面多了一段 `<think>...</think>` 之类的内容,说明没加这个标记,补上就好。

## 第六步(可选):把 LoRA 权重融合进主模型,方便以后直接用

```bash
mlx_lm.fuse \
  --model ./qwen3-1.7b-mlx \
  --adapter-path ./adapters \
  --save-path ./qwen3-1.7b-poetry
```

融合完之后,`./qwen3-1.7b-poetry` 就是一个独立的、自带诗词能力的完整模型,以后直接：

```bash
mlx_lm.generate --model ./qwen3-1.7b-poetry --prompt "写一首关于春天的诗 /no_think"
```

不需要再带着 `--adapter-path` 了。

## 第七步(可选):格律粗校验

```bash
pip install pypinyin
python pingze_check.py "床前明月光，疑是地上霜。举头望明月，低头思故乡。"
```

---

## 常见问题排查

| 问题 | 可能原因 | 解决 |
|---|---|---|
| `zsh: command not found: mlx_lm.convert` | conda 环境没激活,或者装的路径不对 | 确认 `conda activate poetry` 执行过,再 `pip show mlx-lm` 确认装上了;也可以用 `conda env list` 看看当前在哪个环境 |
| 下载模型很慢/卡住 | 网络问题 | 用上面提到的 `HF_ENDPOINT` 镜像,或者用手机热点试试 |
| 提示内存不足 / 程序被系统杀掉 | batch size 或 num-layers 太大 | 按上面"内存报错"部分调小参数,同时训练时关掉其他吃内存的软件(浏览器多标签页等) |
| 生成内容和原诗几乎一模一样 | 训练步数太多导致过拟合 | 减少 `--iters`,或者训练时留意 `--steps-per-eval` 打印出来的验证 loss,开始上升就该停了 |
| 生成内容语句不通、乱七八糟 | 训练不够 | 增加 `--iters` |

## 大概预期

用这套数据 + 1.5B 模型 + LoRA,做出来的模型能：
- 学会"体裁 + 主题"的对应关系,输出格式基本像模像样(字数、句数大致对)
- 用词会有一定的古诗词味道
- 但平仄格律不会 100% 精确合规(小模型本身能力有限),这也是为什么我给你留了 `pingze_check.py` 做后处理校验

如果想要效果更好,后面可以考虑换 `Qwen2.5-3B-Instruct`(16GB 内存量化后依然能跑,但会更吃内存和时间)。

---

跑的过程中不管遇到什么报错,把完整报错信息直接发给我,我帮你分析解决。
