"""Verify the four existing model archives and prepare one cloud-upload bundle."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from vguard.run_state import file_sha256, write_json

PACKAGES=[
    ("outputs/course/resources/VoiceGuard-model-resources-complete.zip",
     "bf2254d9413028820bba5ddb7e8170cf02abe1d820d287d0e049847f00d9e208", "基础在线模型与初始实验资源"),
    ("outputs/paper_quality/VoiceGuard-quality-evaluator-resources.zip",
     "634e697f10622559d704e2f6111a6618bf7b239507001be7883e1aab40dbd2e5", "GE2E、原版 MOSNet、Whisper small.en 等独立评估资源"),
    ("outputs/content_robust/VoiceGuard-content-ctc-resources.zip",
     "6ab8449d3f7b49d6c6875e8559c44c57440e6e00690d6ad2ab0a5ad66d2bd65d", "内容监督与判别混合实验需要的 CTC 权重"),
    ("outputs/vqmivc/vqmivc-official-resources.tar.gz",
     "18ab52c0f01acdb0ddbc42c9e6d8aa9a14382d66871b8418d370f54db10e39b6", "可选 VQMIVC 与声码器迁移诊断权重"),
]


def main():
    output=ROOT/'outputs/submission/upload'
    output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for name,expected,purpose in PACKAGES:
        path=ROOT/name
        digest=file_sha256(path)
        if digest!=expected:
            raise ValueError(f'Archive changed: {name}')
        rows.append({'filename':path.name,'bytes':path.stat().st_size,'sha256':digest,'purpose':purpose})
    readme='''# Voice Guard 模型资源上传包

本包由四个此前已核验的模型归档组成。先校验 SHA256SUMS.txt，再解开对应内层包，按照内层 RESTORE.txt 或 README 恢复。基础在线演示只需基础包；独立结果评估需要评估器包；固定判别混合另需 CTC 包；VQMIVC 仅供迁移诊断。

这是模型资源包，不是完整运行环境。它不包含 Python/CUDA 环境、VCTK 原始语料、用户上传音频或私钥。数据按算法仓库说明下载并构建注册库。上游模型许可证、来源及摘要保留在内层包中，不增加新的授权。

把本 ZIP 上传到自己使用的云盘，生成教师可访问的分享链接和提取码。用未登录的浏览器检查分享权限，再把真实链接填写到仓库 README 和提交信息。当前没有生成云盘链接。

历史实验的冻结协议包含代码摘要。需要精确重放时使用对应证据归档中的执行源码快照；更换代码或输入应使用新的输出目录和新协议，不覆盖原有结果。
'''
    (output/'README.md').write_text(readme,encoding='utf-8')
    (output/'SHA256SUMS.txt').write_text(''.join(f"{r['sha256']}  {r['filename']}\n" for r in rows),encoding='utf-8')
    write_json(output/'model-resources.json',{'created_utc':datetime.now(timezone.utc).isoformat(),
               'share_url':None,'packages':rows,'total_inner_bytes':sum(r['bytes'] for r in rows)})
    archive=output/'VoiceGuard-resources-20261128.zip'
    if archive.exists(): raise FileExistsError(archive)
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as package:
        for name in ('README.md','SHA256SUMS.txt','model-resources.json'):
            package.write(output/name,arcname=name)
        for (source,_,_),row in zip(PACKAGES,rows):
            package.write(ROOT/source,arcname=row['filename'])
    with zipfile.ZipFile(archive) as package:
        if package.testzip() is not None: raise ValueError('Upload archive CRC mismatch')
    receipt={'archive':archive.name,'bytes':archive.stat().st_size,'sha256':file_sha256(archive),
             'crc_verified':True,'inner_packages':rows,'share_url':None}
    write_json(ROOT/'docs/evidence/2026-11-28-submission/model-upload-receipt.json',receipt)
    print(json.dumps({k:v for k,v in receipt.items() if k!='inner_packages'},indent=2))


if __name__=='__main__':main()
