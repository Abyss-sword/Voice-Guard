# VQMIVC 干净参考音频裁剪对照

开发对照沿用[六条已观察参考与四条内容](cohort.json)。只运行原始 VCTK 参考路径，每个目标与内容配对在同一 CPU 环境下分别使用原始参考和固定裁剪参考，复用内容 WAV、声码器种子和全部模型权重。只裁参考音频首尾，以 30 dB 为静音阈值，保留两端各 120 ms，导出双精度 WAV。转换输出仍是 16 kHz PCM16。

完整通过要求 GE2E 判为目标说话人、原版 MOSNet 预测分至少为 3、Whisper small.en WER 不超过 10%。保留逐对转录、GE2E 分差和 WAV 哈希。这批数据只用于干净转换诊断，不能估计防护率，也不能视为新说话人的验证集。

| 指标 | 原始参考 | 裁剪参考 |
| --- | ---: | ---: |
| GE2E 身份正确 | 11/24 | 14/24 |
| 预测 MOS 达标 | 9/24 | 9/24 |
| WER 达标 | 14/24 | 15/24 |
| 完整通过 | 1/24 | 1/24 |
| 平均预测 MOS | 3.074 | 3.076 |
| 平均逐句 WER | 20.63% | 19.56% |

唯一通过的配对始终是 `p230_076` 与 `p232_004`，预测 MOS 从 3.442 到 3.524，WER 均为 0。参考 `p229_072` 裁剪后有三对从身份错误变为正确，但三对的 MOS 都低于 3。四条参考实际发生裁剪；另两条无需裁剪，其八个配对的输出 WAV 哈希逐对一致。该固定裁剪没有扩大完整合格分母，保留默认参考前处理。

[运行协议](protocol.json)、[48 条逐对结果](results.json)和[配对审计](paired-audit.json)均已归档。三组 CPU 运行按完整队列合并，核对了四个跨分片参考的裁剪样本、六份裁剪参考 WAV 和 48 份转换 WAV 的摘要；音频在本地 `outputs/vqmivc/reference-trim-2026-11-18-complete/`。

在可运行 VQMIVC 和独立评分器的仓库根目录复跑。Windows 使用本机归档时可追加 `--native-reference-dir` 和 `--model-dir` 指向已核验的资源目录；Whisper small.en 权重须在缓存中，FFmpeg 须在 `PATH` 中。

```bash
python scripts/audit_vqmivc_clean.py --device cpu --full-eval --compare-reference-trim \
  --cohort docs/evidence/2026-11-18-vqmivc-reference-trim/cohort.json \
  --out outputs/vqmivc/reference-trim-replay
python tools/audit_vqmivc_reference_trim.py outputs/vqmivc/reference-trim-replay --verify-audio
```

审计工具会核对覆盖、重复记录、配对种子和 WAV 摘要，并从每行原始得分重算合格条件。`--verify-audio` 需要原始输出目录中的 WAV；只持有归档 JSON 时可省略此参数。
