# 依赖与模型许可证清单

## 项目代码

AI Voice Studio 自行开发的源码采用 MIT 许可证，详见仓库根目录 `LICENSE`。

## 直接 Python 运行依赖

以下许可证依据 2026-11-20 开发环境的已安装发行版元数据核对。实际构建解析到的版本和许可证会由 `python -m voice_studio.compliance --output dependency-licenses.json` 导出，并随 CI/Windows 构建产物保存。

| 发行版 | 开发环境版本 | 元数据许可证 |
|---|---:|---|
| fastapi | 0.165.0 | MIT |
| uvicorn | 0.54.0 | BSD-3-Clause |
| numpy | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| soundfile | 0.14.0 | BSD 3-Clause License |
| python-multipart | 0.0.34 | Apache-2.0 |
| httpx | 0.28.1 | BSD-3-Clause |

后续新增 [SciPy](https://github.com/scipy/scipy/blob/main/LICENSE.txt)（核心代码 BSD-3-Clause），用于混音重采样。版本由构建报告记录，分发时还需保留对应 wheel 内第三方数学库等组件的许可声明。

该表不是完整传递依赖清单。重新分发构建产物前，必须以对应构建生成的 JSON、wheel 自带许可证文件及上游发行说明为准。

## 外部 AI 引擎

GPT-SoVITS、Applio、Demucs、DiffSinger、OpenUtau、NNSVS 等不会作为本仓库运行依赖打入主程序。适配器只通过 HTTP 或独立进程调用用户另行配置的环境。第三方引擎源码继续受各自许可证约束。

## 模型、声库、数据和音频

源码许可证不覆盖模型权重、vocoder、声库、训练数据、参考录音、歌曲或伴奏。项目默认不分发这些内容。模型和数据登记必须记录来源与授权；`registered_unverified`、`trained_unverified` 只描述登记/流程状态，不代表拥有再分发权。


独立集成测试使用的 Demucs 权重来源与 FSDD 录音许可见 [CPU 验证记录](DEMUCS_CPU.md)。两者均不放入项目发布包。

## GPT-SoVITS CPU 集成测试

以下资源只在独立验证任务使用，不进入应用依赖、仓库或 Windows 发布包。工作流在下载后核验四个权重的 SHA-256，校验值见 [集成脚本](../integration/gpt_sovits_cpu.py)。摘要用于识别文件变更，无法证明再分发许可。

| 资源 | 来源及使用边界 |
|---|---|
| GPT-SoVITS 引擎 | [上游源码许可](https://github.com/RVC-Boss/GPT-SoVITS/blob/main/LICENSE)为 MIT。仅运行 API v2 |
| GPT、SoVITS、HuBERT、RoBERTa | [lj1995 模型仓库](https://huggingface.co/lj1995/GPT-SoVITS)标注 MIT。相关上游 [Chinese HuBERT](https://huggingface.co/TencentGameMate/chinese-hubert-base) 标注 MIT，[中文 RoBERTa](https://huggingface.co/hfl/chinese-roberta-wwm-ext-large) 标注 Apache-2.0。此处按各自模型卡记录，未核实镜像与原版逐字节一致性 |
| 参考语音与原文 | [LJ Speech 数据说明](https://keithito.com/LJ-Speech-Dataset/)标明在美国为公有领域。仅用于本项目短句验证，未获得任何代言或身份使用授权 |
| 语言检测 | 中文分词流程使用 fast-langdetect。[fastText 语种识别权重](https://fasttext.cc/docs/en/language-identification.html)采用 CC BY-SA 3.0，仅由外部引擎临时使用 |
| 回读模型 | [openai/whisper-base](https://huggingface.co/openai/whisper-base) 模型卡标注 Apache-2.0，使用固定版本的 safetensors 权重 |

隔离环境的 Python 依赖见 [sovits-requirements.txt](../integration/sovits-requirements.txt)，并使用 FFmpeg 和 NLTK 数据。主程序的依赖报告不覆盖此独立环境。不得把此说明当作整套环境的再分发许可。
