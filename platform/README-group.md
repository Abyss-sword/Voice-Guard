# 课程平台小组 README

提测说明以平台 Fork 提交分支的根 `README.md` 为准，包含 A036 选题、成员分工、环境、启动命令、样例和验证限制。当前组号尚未分配，暂用 `group_xx_voice_guard` 联调。

教师可直接打开 [华为云公网方法页面](https://121.36.97.231/#/methods/group_xx_voice_guard) 上传音频测试，无需本地安装或 SSH 隧道。2026-11-28 已验证 HTTPS 公网 GPU 请求、五份音频播放和结果下载，详见[部署记录](../docs/28_公网访问部署.md)。

- [平台 Fork 提交分支](https://github.com/Abyss-sword/algorithm_research_frontend/tree/group_xx_submission)
- [算法仓库的接入与验证说明](../docs/10_课程平台接入说明.md)
- [HTTP 适配器](service/adapter.py) · [方法配置](methods/group_xx_voice_guard.json) · [样例来源与摘要](samples/group_xx_voice_guard/sample-provenance.json)

本地平台检出位于本算法仓库的同级 `algorithm_research_frontend/`。正式 PR 待组号分配后发起。
