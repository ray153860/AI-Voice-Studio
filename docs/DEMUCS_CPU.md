# Demucs CPU 集成测试

在 GitHub Actions 中选择 Demucs CPU integration，使用 Run workflow。普通 CI 不下载权重。测试使用临时 Ubuntu 环境，主程序与 Demucs 分开安装。只记录客观指标，任务结束后运行器销毁，不上传模型、输入或输出音频。

- 测试素材来自 [Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset)，作者 Jakobovski 及贡献者，发音人 Jackson，文件 [7_jackson_32.wav](https://github.com/Jakobovski/free-spoken-digit-dataset/blob/26eb9aaf76e81b692f806f9140c2d2777410d7a1/recordings/7_jackson_32.wav)，使用 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。仅作分离、重采样与重混验证。若另行分享改编录音，须按该许可署名、注明改动并相同方式共享。
- [Demucs](https://github.com/facebookresearch/demucs) 4.0.1 使用 MIT 源码许可。使用上游默认 [HTDemucs](https://github.com/facebookresearch/demucs/blob/main/demucs/remote/htdemucs.yaml) 推理，权重来自上游下载服务，不随本项目分发。使用独立的空缓存，记录文件 SHA-256。不要加载不可信权重。
- 只检查人声和伴奏是否能解码、时长与声道是否匹配、是否静音或削波以及重混与输入的相关性。该短语音没有伴奏真值，不能据此评估歌曲的分离质量、泄漏或音色转换效果。

## 验证范围

[首次真实推理日志](https://github.com/ray153860/AI-Voice-Studio/actions/runs/51700507618)使用 Ubuntu CPU、Python 3.11、PyTorch 与 torchaudio 2.8.0 CPU 版、Demucs 4.0.1。两条输出各 23,709 帧、双声道、44,100 Hz。后续运行使用首次下载时观察到的 SHA-256 校验整个权重文件，匹配后才加载。该摘要用于检测变更，不代表上游签名。

[第二次测试](https://github.com/ray153860/AI-Voice-Studio/actions/runs/51700756703)通过产品混音接口输出 WAV，与重采样输入的相关系数约 0.9984。测试通过要求相关系数至少 0.90，音轨非空、互异、无非有限数且峰值低于满幅。Demucs 默认随机移位会导致测量结果略有变化。

[直接复用与 Chrome 验证](https://github.com/ray153860/AI-Voice-Studio/actions/runs/51701244823)从 /api/workflow/separate 取得任务 ID，再将 separation_job_id 交给 /api/workflow/mix。Chrome 打开同一临时工作台，选择原分离任务，检测两个播放器的音频时长并提交回混。此流程不使用私人数据或任何外部语音服务。页面所示的引擎配置状态始终以当前运行环境为准。

## 接口约束

混音使用 separation_job_id 时请传入与分离任务相同的 project_id。无项目的任务使用空项目 ID。不能同时提交上传文件或素材 ID。仅支持已完成的独立分离任务。重试会重新检查任务状态和分轨可用性。任一分轨缺失请重新运行分离任务。
