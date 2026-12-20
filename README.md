# 公共模型升级与专用化回报

在相同的 Qwen 底座上，分别微调容易题、困难题和随机题，再使用同一批独立数据做第二阶段 LoRA。通过 Spider 数据库上的实际 SQL 执行结果，比较每次公共升级怎样改变后续专用化的增益。

**第一次只跑小试。** 一张 A800 80 GB、A100 80 GB 或 H100 80 GB 均可按下列命令起步。不需要多卡、商用 API 或另行标注。先看 [实验设计和预算](PROTOCOL.md)，再按这里的顺序运行。正式训练与评测需要执行方提供 GPU。

**已有结果**　[Qwen2.5-1.5B 正式轮图表与复算方法](results/qwen2.5-1.5b/README.md)涵盖实验二和三。附带的逐题计数可用于在 CPU 上重算指标、区间和难度曲线。

## 1. 环境

建议 Linux x86_64、Python 3.11、16 个 CPU 核心、64 GB 内存、200 GB 可用磁盘。单卡需支持 BF16。Linux 的 SQL 子进程依赖系统库 libseccomp.so.2（Ubuntu 软件包 libseccomp2）。以下示例使用 CUDA 12.8 对应的 PyTorch wheel。若驱动不同，参照 [PyTorch 版本页](https://pytorch.org/get-started/previous-versions/) 选择相应 wheel。

```bash
git clone https://github.com/lintingyee-del/specialization-experiments.git
cd specialization-experiments
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
nvidia-smi
python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())'
python -m unittest discover -s tests -v
```

单测使用临时 SQLite 和本地构造的微型随机 Qwen2、Qwen3，避免下载正式权重。CPU 上另可测试分组、统计和续跑。若 GPU 显存较小，先尝试 `MICRO=1 BATCH=4 bash experiments.sh pilot`。保持同一实验所有分支的参数一致。

## 2. 下载数据与试跑

```bash
bash experiments.sh prepare
bash experiments.sh pilot
```

第一条命令下载 [Spider 题目表](https://huggingface.co/datasets/xlangai/spider) 和 [第三方数据库镜像](https://huggingface.co/datasets/HAL-9001/spider-databases)，仅提取需要的 SQLite 文件和表结构，按库分组，再对 32 道开发题执行自检。首次需联网。若希望使用 [Yale 官方 Spider 1.0](https://yale-lily.github.io/spider) 下载的目录或 ZIP，用下面两条命令代替 prepare。

```bash
python prepare.py --spider-root /path/to/spider_data.zip
python run.py check --data data
```

`python run.py check --all-splits` 可另行检查全体参考查询是否能在所选数据库中执行。此命令不调用模型，也不生成预测。下载的数据库版本会影响结果。本仓库开发时使用以上镜像，去重后核对如下。

| 分组 | 数据库数 | 题数 | 参考查询可执行 |
|---|---:|---:|---:|
| P 公共训练 | 80 | 3,974 | 3,971 |
| S 专用训练 | 40 | 2,025 | 2,025 |
| V 开发 | 20 | 993 | 993 |
| T 留出 | 20 | 1,034 | 1,034 |

3 条 P 参考查询失败，题号为 train-03153、train-04513、train-04514。前者涉及缺失表，后两条有 SQLite 不支持的 INTERSECT 排序写法。选包时自动忽略参考失败的题。T 的部分文本有旧编码，判分器保留原始不可解码字节。上述是数据检查结果，不能当作模型准确率。

第二条 pilot 命令自动加载 [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)，选取两个公共训练包，执行五次 LoRA 训练，评估六个模型状态。只用 P、S 和 V，不加载 T。默认约 9,696 次回答，若无法形成严格难度配对，保留 selection.csv 并报告原因。结束后查看：

- `runs/pilot/findings.md` 和 `metrics.csv` 包含公共准确率、私人增益及变化。
- `runs/pilot/packages.csv` 记录入选条件、配对类型和 token 数。检查实际题数、难度差距和训练资源是否接近。
- `python budget.py runs/pilot` 根据实际训练、生成和判分时间估算同规模正式轮用时。不要将 1.5B 速度套到 7B。

## 3. 正式实验

| 命令 | 内容 | 输出目录 |
|---|---|---|
| `bash experiments.sh full` | 1.5B 定向升级、随机包对照、独立难度分组和三训练种子 | runs/main |
| `bash experiments.sh cross` | 补跑 [Qwen2](https://huggingface.co/Qwen/Qwen2-1.5B-Instruct) 和 [Qwen3](https://huggingface.co/Qwen/Qwen3-1.7B)，复用 full 的中间代结果 | runs/early、runs/late、runs/cross |
| `bash experiments.sh pilot7` | [Qwen2.5-7B](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) 单独测吞吐和小试 | runs/pilot7 |
| `bash experiments.sh full7` | 7B 独立重新选包、复现主实验 | runs/large |

中断后使用相同参数、相同数据和相同输出路径重新运行，已保存的 adapter 和完整生成批次会被复用。每个输出目录只用于一次实验配置，更换训练数据或模型版本时指定新目录。不要并发写同一个目录。若只想重算统计，直接运行 `python report.py runs/main` 或 `python report.py runs/early runs/main runs/late --cross runs/cross`。

- 可用环境变量 DATA、OUT、MICRO、BATCH、MAX_LENGTH 分别设置数据目录、输出父目录、训练微批量、生成并发数、最大输入长度。脚本默认依次为 data、runs、4、16、4096。
- 例如 `MICRO=2 BATCH=8 OUT=runs2 bash experiments.sh pilot7`。若要把公共训练翻倍，在独立开发目录执行 `python run.py pilot --public-epochs 2 --out runs/pilot_double`。私有训练仍为一遍。
- 离线服务器可提前复制整个 data/ 和相应模型目录，执行 `python run.py pilot --model /path/to/local-model --out runs/offline_pilot`。首次联网机器可用 `hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir models/main` 获取模型。
- 默认报 SQLite 原库执行准确率。单独的多库测试套件、扩展项目和真人决策实验未包含在这些命令中。

## 4. 交付结果

请将本次运行的输出目录、data/splits.csv、完整命令、环境版本、发生的错误和任何参数改变一起交回。建议先发小试的汇总与耗时，原始分片和权重可另行传输。不要上传整套数据库、缓存或账号凭据。

| 文件 | 内容 |
|---|---|
| settings.json、runtime.json、runs.csv | 参数、运行环境、训练耗时与显存峰值 |
| adapters/、packages.csv、selection.csv | 每阶段的权重、训练顺序和初始成功率。仅跨代的运行没有 selection.csv |
| generations/、failures.csv、throughput.csv | 每批压缩 JSONL 的原始 SQL、执行结果、错误分类和计时 |
| evaluation.csv、excluded_questions.csv | 逐题成功次数、采样次数和无效参考题 |
| metrics.csv、by_database.csv、by_difficulty.csv、direction.csv | 按种子汇总、删库敏感性、难度曲线及公共升级方向。后两项限有独立分组的实验 |
| cross_generation.csv、cross_by_database.csv、cross_findings.md | 跨代比较 |

报告中 M 是通用准确率，Q 是专用准确率，D = Q − M。主要比较为 delta_D_H_minus_E。即使它大于零，也要分别检查 delta_D_H 和 delta_D_E 是否异号、两组公共质量是否提高，以及投入与提升幅度是否可比。参见 [判读规则](PROTOCOL.md)。

## 5. 文件与来源

[prepare.py](prepare.py) 准备题目和库，[design.py](design.py) 抽取训练包，[engine.py](engine.py) 训练与生成，[judge.py](judge.py) 在独立进程中只读执行 SQL，[run.py](run.py) 组织实验，[report.py](report.py) 实现配对统计和数据库 bootstrap。请在独立实验机器上使用不含生产数据的 Spider 副本。

数据来自 Yu 等的 [Spider 1.0](https://yale-lily.github.io/spider)（[论文](https://aclanthology.org/D18-1425/)）。权重来自 [Qwen](https://huggingface.co/Qwen)。请遵循各自发布页面的数据和模型许可。本仓库不再分发权重或数据库。
