# 华为云公网访问验收

此目录保留首次 HTTP 部署的历史记录。当前入口已升级为 [HTTPS](https://121.36.97.231/#/methods/group_a036_voice_guard)，HTTP 自动跳转；最新验证见 [HTTPS 证据](../2026-11-28-https/README.md)。

2026-11-28 18:31（北京时间），从维护电脑经公网完成验证。首页为 [http://121.36.97.231/](http://121.36.97.231/)，当前入口为 [Voice Guard 方法页面](http://121.36.97.231/#/methods/group_a036_voice_guard)。

云端为原 ECS `voiceguard-gpu`，Tesla T4 15360 MiB。Caddy 2.11.9 提供静态网页，将 `/api/*` 转发到 `127.0.0.1:8020`。Caddy 和 `voiceguard-platform` 均为 active、enabled。公网仅使用 HTTP 80；没有配置域名或 HTTPS。

| 检查 | 实际观察 | 证据 |
| --- | --- | --- |
| 首页、配置和健康接口 | HTTP 200；发布配置使用公网 `/api/process`，健康状态 ok | [API 收据](api-verification.json) |
| 公网真实音频请求 | 原始 VG、300/200 步、ε=0.05；云端处理 28.0 秒，全部验证约 30.59 秒 | [API 收据](api-verification.json) |
| 文件下载 | 5 个 WAV 非空、采样有限；JSON 可解析，记录每个文件 SHA-256 | [API 收据](api-verification.json) |
| Edge 网页实际操作 | 上传样例、点击开始处理、显示 6 个产物；五个音频播放时间均推进 | [浏览器收据](browser-verification.json) |
| 网页下载 | 点击保护后音频下载，所得 WAV 与公网文件摘要一致；无 pageerror | [浏览器收据](browser-verification.json) |
| 云端适配器更新 | 保留旧适配器备份，更新到当前已测版本；4 项接口测试通过后重启 | [部署收据](deployment.json) |

该快速请求的干净转换没有通过身份筛选，在线结果如实显示未通过；本轮验证说明公网处理链路可用，不代表防护指标达标。MOS/WER 未在线计算。

[方法页截图](../2026-11-28-https/method-page.png) · [真实处理结果截图](results.png)。浏览器请求与 API 请求是两次独立运行，任务编号分别在各自收据中，音频摘要无需相同。

[包清单](bundle-manifest.json) 保留构建时的 `public_verified=false`；随后完成实际部署和外部测试，最终状态记在 [deployment.json](deployment.json) 的 `public_verified=true`。原构建清单不作事后修改。

旧后端备份位于云端 `/root/voiceguard-public/2026-11-28-public/backend-before/`；网页版本位于 `/var/www/voiceguard/releases/20261128T102900Z-4282`，`current` 指向本次发布。复跑和维护见[公网部署手册](../../../deploy/README.md)。实例需保持开机。
