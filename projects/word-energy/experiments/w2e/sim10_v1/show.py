import json,sys
for i in sorted((i for i in map(json.loads,open('runs/dev.jsonl')) if i['pairs']>5e7),key=lambda i:-i.get('rho',0)): print(i['update'].ljust(14),i['lr'],i['s'],i['seed'],i['status'],*[round(i.get(k,0),4) for k in ('rho','r10','dev_teacher','dev_human','rms','max_field','seconds')])
