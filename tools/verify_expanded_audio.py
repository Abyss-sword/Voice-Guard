"""Check generated WAV bytes against independent score records on the GPU host."""
from pathlib import Path
import hashlib,json

root=Path('outputs/expanded_20261212')
seen={}
for batch in ('validation','extension'):
    for index in range(4):
        part=root/batch/f'part-{index}'
        for row in json.loads((part/'results.json').read_text())['rows']:
            folder=part/row['utterance']
            for label,version,filename in [('original','clean','reference'),('defended',row['profile'],'reference'),
                    ('clean_vc','clean',row['content']),('protected_vc',row['profile'],row['content'])]:
                wav=folder/version/(filename+'.wav')
                if wav not in seen: seen[wav]=hashlib.sha256(wav.read_bytes()).hexdigest()
                if row[label]['sha256']!=seen[wav]: raise ValueError(wav)
print('Matched unique WAV files:',len(seen))
