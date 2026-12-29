# 华为云 HTTPS 验收

2026-11-28 18:45（北京时间），公网入口升级为 [https://121.36.97.231/](https://121.36.97.231/)，当前入口为 [Voice Guard 方法页面](https://121.36.97.231/#/methods/group_a036_voice_guard)。HTTP 入口返回 308，自动跳转 HTTPS。

使用 Let’s Encrypt YE1 签发的公网 IP 证书，SAN 为 `IP Address:121.36.97.231`。本机默认信任库和 Edge 均正常校验证书，没有使用自签证书、`-k` 或忽略证书错误选项。协商 TLS 1.3。Caddy 2.11.9 使用 `shortlived` profile、HTTP-01 验证和 `default_sni`，避免无 SNI 的 IP 访问无法选择正确证书。

| 验证 | 结果 | 记录 |
| --- | --- | --- |
| 证书链和 IP 匹配 | 默认信任校验通过，TLS 1.3 | [TLS 收据](tls-verification.json) |
| HTTP 自动跳转 | 308 → `https://121.36.97.231/` | [TLS 收据](tls-verification.json) |
| HTTPS 真实音频请求 | 原始 VG、300/200 步；GPU 处理 23.9 秒，验证约 24.77 秒 | [API 收据](api-verification.json) |
| 六份结果下载 | 5 个 WAV 非空且采样有限，报告可解析，记录 SHA-256 | [API 收据](api-verification.json) |
| Edge 页面操作 | 实际上传、显示六份结果、播放五份音频、下载保护后 WAV | [浏览器收据](browser-verification.json) |
| 浏览器安全上下文 | `secure_context=true`，无 HTTP 资源请求，无 pageerror | [浏览器收据](browser-verification.json) |

[方法页截图](method-page.png) · [处理结果截图](results.png)。快速样例的干净 VC 身份检查未通过，界面如实报告；本轮验证部署与传输，不代表防护指标达标。

[部署收据](deployment.json) 记录了构建包摘要、云端配置、网页版本及各证据文件摘要。[原构建清单](bundle-manifest.json) 的未验证标记属于部署前状态，保留原样。

IP 证书有效期为 160 小时。Caddy 自动续期策略已启用，并已获取 CA 给出的续期计划；当前计划时刻为北京时间 2026-12-02 03:31，可能在后续刷新中调整。本轮未跨周期观察续签。证书当前到期时刻为北京时间 2026-12-05 09:43。证书与私钥保留在云端 Caddy 数据目录中，私钥未下载或归档。

配置与复跑命令见[公网部署手册](../../../deploy/README.md)。80 用于 HTTP 自动跳转及 CA 验证，443 用于 HTTPS，两条安全组规则均应保留；实例及 Caddy 需保持运行。
