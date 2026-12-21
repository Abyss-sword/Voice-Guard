# 华为云部署

部署到新机器请先看[云端部署指南](https://github.com/Abyss-sword/algorithm_research_frontend/blob/group_a036_submission/docs/A036-cloud.md)。以下保留原华为云实例的部署示例。网页提供四种方法，原始 VG 有快速和完整步数两种设置，见[五组对照](../docs/40_VG完整步数对照.md)。

Ubuntu 22.04、Tesla T4、PyTorch 2.5.1。按[首页](../README.md)准备 GPU 环境，运行 `python scripts/demo.py --device cuda`，检查 `http://127.0.0.1:8020/health`。后台服务名为 `voiceguard-platform`。

将课程前端检出到同级 `algorithm_research_frontend`，安装 Node 依赖后，在算法目录运行：

```bash
python deploy/prepare_public.py --origin https://121.36.97.231 --out outputs/site-release
```

将生成的压缩包解到 ECS 的新目录，在该目录运行 `sudo bash install.sh /root/voiceguard`。Caddy 提供静态页面与 `/api/` 反向代理，公网开放 80 和 443，后端只监听回环。更换实例时同步修改公网地址和方法配置。模型下载文件保存在发布目录的 `downloads/`，更新网站时保留。

使用 `python tools/verify_public.py --origin https://121.36.97.231 --audio platform/samples/group_a036_voice_guard/input.wav --out outputs/public-check.json` 验证实际处理和下载。服务器停机期间可使用本地模型包。
