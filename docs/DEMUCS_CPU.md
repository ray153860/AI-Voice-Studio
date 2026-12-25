# Demucs CPU 集成测试

在 GitHub Actions 中选择 Demucs CPU integration，使用 Run workflow。普通 CI 不下载权重。测试使用临时 Ubuntu 环境，主程序与 Demucs 分开安装。只记录客观指标，任务结束后运行器销毁，不上传模型、输入或输出音频。

- 测试素材来自 [Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset)，作者 Jakobovski 及贡献者，发音人 Jackson，文件 [7_jackson_32.wav](https://github.com/Jakobovski/free-spoken-digit-dataset/blob/26eb9aaf76e81b692f806f9140c2d2777410d7a1/recordings/7_jackson_32.wav)，使用 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。仅作分离、重采样与重混验证。若另行分享改编录音，须按该许可署名、注明改动并相同方式共享。
- [Demucs](https://github.com/facebookresearch/demucs) 4.0.1 使用 MIT 源码许可。使用上游默认 [HTDemucs](https://github.com/facebookresearch/demucs/blob/main/demucs/remote/htdemucs.yaml) 推理，权重来自上游下载服务，不随本项目分发。使用独立的空缓存，记录文件 SHA-256。不要加载不可信权重。
- 只检查人声和伴奏是否能解码、时长与声道是否匹配、是否静音或削波以及重混与输入的相关性。该短语音没有伴奏真值，不能据此评估歌曲的分离质量、泄漏或音色转换效果。
