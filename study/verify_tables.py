"""Check all table cells against the exported CSVs and validate the bibliography linkage."""
from pathlib import Path
import csv, re, json, hashlib
d=Path(__file__).parent
data=d/'data'
def read(p):return list(csv.DictReader((data/p).open(encoding='utf8')))
tex=(d.parent/'paper'/'results.tex').read_text(encoding='utf8')
body=(d.parent/'paper'/'main.tex').read_text(encoding='utf8')
bib=(d.parent/'paper'/'references.tex').read_text(encoding='utf8')
refs=list(dict.fromkeys(re.findall(r'\\cite\{(.+?)\}',body+tex)))
assert refs==re.findall(r'\\bibitem\{(.+?)\}',bib) and len(refs)==12
cr=d.parent/'public'
for row in map(json.loads,(cr/'queries.jsonl').read_text().splitlines()):
    p=cr/row['file']
    assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
    assert json.loads(p.read_bytes())['message']['DOI'].lower() in bib.lower()
tab=re.findall(r'\\midrule(.*?)\\bottomrule',tex,flags=re.S)
assert len(tab)==2
def vals(table):
    return [[float(item.strip()) for item in row.split('&')[1:]] for row in table.strip().split(r'\\') if row.strip()]
a=vals(tab[0])
b=vals(tab[1])
metrics={r['method']:r for r in read('metrics.csv') if r['noise']=='5'}
a0=[]
for z in ['N','B','G','V','K']:
    a0.append([round(float(metrics[z+'_'+k]['vpt']),3) for k in ['raw','lin','fit']]+[round(float(metrics[z+'_'+k]['bad'])*100,1) for k in ('raw','fit')])
assert a==a0,(a,a0)
rep={(int(r['rep']),r['method']):float(r['mean']) for r in read('replications.csv')}
analog={int(r['trial']):float(r['horizon']) for r in read('analog.csv')}
b0=[]
for trial in range(4):
    val=lambda m:float(metrics[m]['vpt']) if not trial else rep[(trial,m)]
    b0.append([round(n,3) for n in [val('N_raw'),val('N_lin'),analog[trial],val('N_fit'),val('G_fit'),val('K_eq')]])
assert b==b0,(b,b0)
print('PASS 49 numeric table cells and 12 DOI citation links in citation order.')
