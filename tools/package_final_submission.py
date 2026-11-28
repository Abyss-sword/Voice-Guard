"""Package reviewed course artifacts without model weights or build intermediates."""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "deliverables/final-2026-11-28"
OUTPUT = ROOT / "outputs/submission"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    pdf = FINAL / "石锐杰2665_张书瑞1984_Voice_Guard_实验报告_LaTeX.pdf"
    shutil.copyfile(FINAL / "latex/report.pdf", pdf)
    source = FINAL / "Voice_Guard_LaTeX源码.zip"
    source_paths = [FINAL / "latex" / name for name in
                    ("report.tex", "references.bib", "README.md", "header.tex", "manuscript.md")]
    source_paths += sorted((FINAL / "latex/figures").glob("*.png"))
    with zipfile.ZipFile(source, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in source_paths:
            archive.write(path, path.relative_to(FINAL / "latex").as_posix())
    with zipfile.ZipFile(source) as archive:
        assert archive.testzip() is None

    (FINAL / "README.md").write_text("""# Voice Guard 最终交付材料

成员：石锐杰 2665（组长）、张书瑞 1984。组号尚未分配。

| 文件 | 用途 |
| --- | --- |
| [LaTeX 排版实验报告](石锐杰2665_张书瑞1984_Voice_Guard_实验报告_LaTeX.pdf) | 推荐提交版本，11 页，含公式、图表、目录和参考文献 |
| [LaTeX 源码包](Voice_Guard_LaTeX源码.zip) | 可独立编译的 tex、BibTeX、四幅图和说明；不含编译中间文件 |
| [源码目录](latex/README.md) | XeLaTeX / BibTeX 编译步骤；主文件为 report.tex |
| [最终汇报 PPT](Voice_Guard_9分钟最终汇报.pptx) | 14 页、可编辑，含来源与讲稿备注；总计划 540 秒 |
| [普通排版报告](石锐杰2665_张书瑞1984_Voice_Guard_课程报告.pdf) | 同一正文的 8 页备选版本；提交时选一个 PDF 即可 |

[最终报告正文](../../docs/30_最终课程报告.md) · [两人讲稿](../../docs/31_最终9分钟讲稿.md) · [资源索引](../../docs/32_资源索引与恢复.md) · [验收自查](../../docs/08_验收自查.md) · [提交信息](../提交信息模板.md)

推荐报告已用 XeLaTeX 和 BibTeX 编译并逐页检查；PPT 已通过结构、布局、字体检查和逐页预览。后端 65 项测试、前端 6 项测试、生产构建及双仓库配置契约检查通过。

完整独立验证：固定混合候选联合 15/23，基线 14/23；两个人物聚类差值区间均跨零，不能宣称稳定提升。在线仅有 vg 与 vg-projected，离线混合候选未上线。

模型上传合集单独位于本机 `outputs/submission/upload/VoiceGuard-resources-20261128.zip`，约 1.46 GB，摘要及 CRC 已核验；不放入报告包或 Git。云盘链接尚未生成。轻量提交包位于本机 `outputs/submission/VoiceGuard-final-submission-20261128.zip`，不包含模型。

尚需本人完成：组号分配后更新正式信息；上传模型并回填真实分享链接；提交课程成果 PR；两人演练与互评；验收后按课程要求发送报告邮件。当前材料不代表已正式提交或验收通过。
""", encoding="utf-8")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    package = OUTPUT / "VoiceGuard-final-submission-20261128.zip"
    members = [pdf, source, FINAL / "Voice_Guard_9分钟最终汇报.pptx", FINAL / "README.md"]
    members += [ROOT / name for name in (
        "docs/31_最终9分钟讲稿.md", "docs/32_资源索引与恢复.md", "deliverables/提交信息模板.md")]
    with zipfile.ZipFile(package, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in members:
            archive.write(path, path.name)
    with zipfile.ZipFile(package) as archive:
        assert archive.testzip() is None

    artifacts = [pdf, source, FINAL / "Voice_Guard_9分钟最终汇报.pptx",
                 FINAL / "石锐杰2665_张书瑞1984_Voice_Guard_课程报告.pdf", package]
    receipt = {
        "date": "2026-11-28", "group": "尚未分配",
        "artifacts": [{"path": p.relative_to(ROOT).as_posix(), "bytes": p.stat().st_size,
                       "sha256": digest(p)} for p in artifacts],
        "validation": {"latex_pdf_pages": 11, "standard_pdf_pages": 8, "slides": 14,
                       "all_pages_visually_reviewed": True, "backend_tests_passed": 65,
                       "frontend_tests_passed": 6, "frontend_build_passed": True,
                       "platform_contract_passed": True, "zip_crc_passed": True},
        "model_upload_receipt": "docs/evidence/2026-11-28-submission/model-upload-receipt.json",
        "cloud_share_uploaded": False, "formal_course_pr_submitted": False,
        "remaining": ["组号分配后更新", "上传模型并填写云盘链接", "正式课程PR", "演练与互评", "验收后的邮件提交"],
    }
    target = ROOT / "docs/evidence/2026-11-28-submission/final-artifacts.json"
    target.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
