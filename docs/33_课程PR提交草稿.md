# 课程成果 PR 草稿

组号尚未分配，本文件仅为可检查的提交正文，未向教师或课程仓库发消息。真实组号分配后统一修改方法 ID、文件与目录、索引、后端启动参数和 README，再按指南创建一个成果 PR 并保持打开。

目标为 `lym-lab/algorithm_research_frontend:main`，来源为本组 Fork `Abyss-sword/algorithm_research_frontend` 的提交分支。当前分支 `group_xx_submission` 只作联调，不用占位组号冒充正式标题。

正式标题格式：`第<实际组号>组-A036 Voice Guard 语音隐私主动防御`。

## 本组与入口

- 成员：石锐杰（2665，组长），张书瑞（1984）。
- 方法：A036 Voice Guard，当前联调 ID 为 `group_xx_voice_guard`。
- 小组 README：https://github.com/Abyss-sword/algorithm_research_frontend/blob/group_xx_submission/README.md
- 算法源码：https://github.com/Abyss-sword/Voice-Guard/tree/codex/huawei-ecs-reproduction
- 在线验收：https://121.36.97.231/#/methods/group_xx_voice_guard
- 配置：`public/methods/group_xx_voice_guard.json`。
- 适配器：`algorithms/group_xx_voice_guard/adapter.py`。
- 样例与来源：`public/samples/group_xx_voice_guard/`。

## 本组完成内容

补全可微语音特征与心理声学掩蔽，实现两阶段时域防护、质量修正与固定判别混合研究。完成原法、消融、固定新句、配对信道和内容源实验，并用独立 GE2E、原版 MOSNet、Whisper small.en 评估后续候选。完整独立混合验证的完整联合为 15/23，同句基线 14/23；两个端点的按人物聚类差值区间均跨零，未建立稳定增益。后续无改善结果保留。

华为云 Ubuntu 22.04、Tesla T4，FastAPI 和 Caddy 提供受信任 HTTPS。已实测真实音频请求、五份音频播放、六份产物下载，无混合内容请求和页面脚本错误。实例需在验收期间开机，证书续期由 Caddy 管理。

在线选项为原始 VG 和谱投影，离线 `lda_blend50` 未作为在线方法，不把在线快速演示归为离线独立验证。上传限 0.25–8 秒，结果保留及取消行为在 README 中说明。闭集身份检查不认证未知人物，在线不计算 MOS/WER。

## 验证与提交前补全

测试和构建结果以本次收尾验证收据为准。提交时提供实际分支与根 README，保留输入输出样例和可复现命令。未上传用户任务、模型、环境或密钥。资源合集已准备，云盘链接尚未生成。

真实组号分配、方法 ID 替换、资源分享链接和本人问卷仍待闭环。PR 创建后记录真实 URL；本草稿不等于已提交、已收录或已验收。
