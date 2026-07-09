> 说明:这是给有 NVIDIA 显卡/CUDA 环境用的方案。如果你用的是 Mac (Apple Silicon),
> 请直接看上一级目录的 `README.md`(MLX 方案),不需要看这份。

# 诗词小模型训练包 - 使用说明(CUDA / 云端 GPU 版)

这个文件夹里的东西我已经帮你准备好了,你只需要在**有 GPU 的机器**(自己的显卡 或 云端如 AutoDL/恒源云/阿里云等)上,把这个文件夹传上去,照着下面步骤跑命令即可。

## 文件夹内容

| 文件 | 说明 |
|---|---|
| `poetry_train.json` | 训练集,19594 条指令数据,取自唐诗三百首/宋词三百首 + 全唐诗宋词部分扩展数据 |
| `poetry_val.json` | 验证集,1032 条 |
| `dataset_info.json` | LLaMA-Factory 需要的数据集注册信息 |
| `poetry_lora_sft.yaml` | LoRA 训练配置文件,写好了默认参数,可直接用 |
| `pingze_check.py` | 格律粗校验小工具,生成诗后可以跑一下看看是否合规 |

数据分布:七绝 2665 条、五绝 1331 条、七律 1544 条、五律 4331 条、词 9723 条(词受限于原始数据标题信息缺失,主题统一标注为"咏怀",如果你想让词的主题更精确,可以后续自己补充标题信息,我在下面"可选优化"里说明了怎么做)。

---

## 第一步:把这个文件夹传到你的 GPU 机器上

如果是云端 GPU(比如 AutoDL),开机后用它自带的 JupyterLab 或者 `scp`/网盘中转把整个文件夹上传上去。

## 第二步:安装 LLaMA-Factory

```bash
git clone https://github.com/hiyouga/LLaMA-Factory.git
cd LLaMA-Factory
pip install -e ".[torch,metrics]"
```

## 第三步:把数据接入 LLaMA-Factory

把本文件夹里的 `poetry_train.json`、`poetry_val.json` 复制到 `LLaMA-Factory/data/` 目录下,再把 `dataset_info.json` 里的两段内容,合并进 `LLaMA-Factory/data/dataset_info.json`(直接把这两个 key 加进去即可,注意 JSON 格式,前后要用逗号隔开)。

```bash
cp poetry_train.json poetry_val.json /path/to/LLaMA-Factory/data/
# 然后手动编辑 /path/to/LLaMA-Factory/data/dataset_info.json,把 poetry_train / poetry_val 两段加进去
```

## 第四步:开始训练

把 `poetry_lora_sft.yaml` 复制到 LLaMA-Factory 目录下,然后:

```bash
cd LLaMA-Factory
llamafactory-cli train poetry_lora_sft.yaml
```

第一次运行会自动从 Hugging Face 下载 Qwen2.5-1.5B-Instruct 底座模型(约 3GB),如果下载慢或连不上,可以改用国内镜像,在命令前加:

```bash
export HF_ENDPOINT=https://hf-mirror.com
llamafactory-cli train poetry_lora_sft.yaml
```

训练大概几十分钟到几小时(取决于显卡),19594 条数据、3 个 epoch,单张消费级显卡(如 3090/4090)预计 1~2 小时内能跑完。

## 第五步:测试效果

```bash
llamafactory-cli chat \
  --model_name_or_path Qwen/Qwen2.5-1.5B-Instruct \
  --adapter_name_or_path ./output/poetry-lora \
  --template qwen
```

输入例如:
```
请以'秋思'为主题,写一首七言绝句
```

看模型输出是否像样。

## 第六步(可选):格律粗校验

```bash
pip install pypinyin
python pingze_check.py "床前明月光，疑是地上霜。举头望明月，低头思故乡。"
```

会输出字数句数是否合规、押韵是否一致、逐字平仄。**注意这是按现代普通话拼音估算的简化版**,和古代平水韵有出入,只能做初步参考,不是权威判断。

---

## 如果你没有 GPU,想租云端

- **AutoDL**(国内,新手友好,按小时计费):选一张 RTX 3090/4090 的实例,预装 PyTorch 镜像,按上面步骤操作即可,1.5B 模型训练几小时的花费大概几块到十几块钱。
- 阿里云/腾讯云也有类似的 GPU 按量付费实例,配置更繁琐一些。

---

## 常见问题排查

| 问题 | 可能原因 | 解决 |
|---|---|---|
| CUDA out of memory | batch size 太大 | 把 yaml 里 `per_device_train_batch_size` 调小,比如改成 2 或 1 |
| 下载模型很慢/连不上 | 网络问题 | 用上面提到的 `HF_ENDPOINT` 镜像 |
| 生成内容和原诗几乎一样 | 过拟合 | 减少 `num_train_epochs`,或增大数据量 |
| 生成内容语句不通 | 训练不充分 | 增加 epoch,或检查数据格式是否有问题 |

## 可选优化方向

1. **补充词的主题标注**:当前词数据里 topic 统一写"咏怀",如果想让词的生成主题更精准,可以人工或用规则给宋词全集数据补充标题/主题信息,重新生成数据集。
2. **扩大数据量**:当前只用了全唐诗/宋词的一部分分片(各 10~15 个文件),`chinese-poetry` 仓库里还有更多数据可以加进来。
3. **换更大底座模型**:把 yaml 里 `model_name_or_path` 换成 `Qwen/Qwen2.5-3B-Instruct` 或 `7B-Instruct`,效果会更好,但需要更大显存。

---

跑的过程中遇到任何报错,把报错信息发给我,我帮你分析。
