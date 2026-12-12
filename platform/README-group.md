# A036 接口

网页接口提供原始 VG 和谱投影。[合成反馈与筛选](../docs/37_稀疏谱投影与试合成筛选.md)在离线实验中运行，可直接[试听三种合成结果](../deliverables/audio/p228-三段合成音.wav)。

启动见[项目首页](../README.md)。本机服务为 `http://127.0.0.1:8020`，公网服务为 `https://121.36.97.231/api`。`GET /health` 返回 `status: ok` 后可调用 `POST /process`。

以 multipart 表单发送 `method_id=group_a036_voice_guard`、音频文件 `defend_audio` 和 JSON 字符串 `parameters`。可选的 `adv_audio` 提供参考；留空时从注册库选取。支持 WAV、MP3、FLAC、Ogg，8–96 kHz，单声道或双声道。每段 0.25–8 秒，最多 30 MiB。

| 参数 | 默认值 | 含义 |
|---|---|---|
| `method` | `vg` | `vg-projected` 额外做谱投影 |
| `eps` | 0.05 | 扰动强度，范围 0.02–0.30 |
| `fast_mode` | true | 300/200 步，关闭后为 3000/1500 步 |
| `target_speaker` | 空 | 自动匹配，或指定注册编号如 p225 |
| `preserve_context` | false | 保留裁剪区间外的原音 |

`adv_audio` 同时提供扰动方向和两次语音转换的内容。响应的 `artifacts` 包含原音、保护音、扰动、两份转换音和处理报告。下载地址相对于请求地址解析。[配置文件](methods/group_a036_voice_guard.json) · [试听样例](samples/group_a036_voice_guard/)

服务一次计算一个任务。取消请求只会结束浏览器的等待，已开始的计算可能继续。处理结束后删除上传临时文件，失败时清理任务目录。成功结果保存在 `outputs/platform_jobs/<任务编号>/`，没有自动过期时间。下载完成后，服务管理员可按返回的 `meta.job_id` 删除对应目录；删除后原链接失效。
