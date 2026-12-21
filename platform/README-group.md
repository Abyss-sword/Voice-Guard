# A036 接口

网页版默认选择自适应谱投影、快速模式和保留首尾。选择 p245 样例可直接试跑。下表列出旧客户端不传参数时的接口默认值。

启动见[项目首页](../README.md)。本机服务为 `http://127.0.0.1:8020`，公网服务为 `https://121.36.97.231/api`。`GET /health` 返回 `status: ok` 后可调用 `POST /process`。

以 multipart 表单发送 `method_id=group_a036_voice_guard`、音频文件 `defend_audio` 和 JSON 字符串 `parameters`。可选的 `adv_audio` 提供参考；留空时从注册库选取。支持 WAV、MP3、FLAC、Ogg，8–96 kHz，单声道或双声道。每段 0.25–8 秒，最多 30 MiB。

| 参数 | 默认值 | 含义 |
|---|---|---|
| `method` | `vg` | `vg` 原始、`vg-fast` 快速谱投影、`vg-feedback` 追加合成反馈、`vg-adaptive` 按需再调预算。兼容旧接口 `vg-projected` 的 1000 步细化 |
| `eps` | 0.05 | 扰动强度，范围 0.02–0.30 |
| `fast_mode` | true | 300/200 步，关闭后为 3000/1500 步 |
| `target_speaker` | 空 | 空值用上传原音作临时参考，已注册样例可填 p245 |
| `preserve_context` | false | 保留裁剪区间外的原音 |

[五组对照](../docs/40_VG完整步数对照.md)包含两种原始 VG 设置。传 `method=vg`，分别将 `fast_mode` 设为 `true` 或 `false`，即可切换快速和完整步数。单次在线声纹相似度与离线完整防护率的统计方式不同。

`adv_audio` 同时提供扰动方向和两次语音转换的内容。响应的 `artifacts` 包含原音、保护音、扰动、两份转换音和处理报告。下载地址相对于请求地址解析。[配置文件](methods/group_a036_voice_guard.json) · [试听样例](samples/group_a036_voice_guard/)

表单可附带 32 位小写十六进制随机值 `progress_token`，提交期间用 `GET /progress/{token}` 查询当前阶段，任务结束即清除进度。报告里的 `stage_seconds` 是各阶段耗时，`protection.selected` 是复核后实际采用的方案，`decisions` 说明采用、跳过或回退原因。信噪比按处理区间计算。空编号时仅报告相对原音的 ECAPA 余弦相似度，身份判定为空。

反馈的三条优化内容、两条复核内容和目标音色均值随[算法源码](../vguard/feedback_assets/)提供，沿用原推理包。网页使用 ECAPA 进行反馈和展示，实验报告另用独立模型和固定测试句评分。

服务一次计算一个任务。取消请求只会结束浏览器的等待，已开始的计算可能继续。处理结束后删除上传临时文件，失败时清理任务目录。成功结果保存在 `outputs/platform_jobs/<任务编号>/`，没有自动过期时间。下载完成后，服务管理员可按返回的 `meta.job_id` 删除对应目录；删除后原链接失效。
