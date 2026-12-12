# A036 接口

启动见[项目首页](../README.md)。本机服务为 `http://127.0.0.1:8020`，公网服务为 `https://121.36.97.231/api`。`GET /health` 返回 `status: ok` 后可调用 `POST /process`。

以 multipart 表单发送 `method_id=group_a036_voice_guard`、音频文件 `defend_audio` 和 JSON 字符串 `parameters`。可选的 `adv_audio` 提供参考；留空时从注册库选取。支持 WAV、MP3、FLAC、Ogg，8–96 kHz，单声道或双声道。每段 0.25–8 秒，最多 30 MiB。

| 参数 | 默认值 | 含义 |
|---|---|---|
| `method` | `vg` | `vg-projected` 额外做谱投影 |
| `eps` | 0.05 | 扰动强度，范围 0.02–0.30 |
| `fast_mode` | true | 300/200 步，关闭后为 3000/1500 步 |
| `target_speaker` | 空 | 自动匹配，或指定注册编号如 p225 |
| `preserve_context` | false | 保留裁剪区间外的原音 |

响应的 `artifacts` 包含原音、保护音、扰动、两份转换音和处理报告。下载地址相对于请求地址解析。[配置文件](methods/group_a036_voice_guard.json) · [试听样例](samples/group_a036_voice_guard/)
