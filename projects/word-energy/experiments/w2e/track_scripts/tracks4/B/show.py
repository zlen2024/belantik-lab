import json,sys
for l in open(sys.argv[1]):
    d=json.loads(l); print('##',*[d[k] for k in('M','K','ctx','warm','gap','reps','sharedkey')],'cpu/rep',d.get('cpu_s_per_rep'),'wall',d.get('wall_s_per_rep'),d.get('chains'),d['seconds'])
    for k,v in d.items():
        if isinstance(v,dict): print('  ',k,'slope %.3f±%.3f'%tuple(v['slope']),*['%s %.3f'%(q,v[q]) for q in('corr1','corrR','sd','noise1') if q in v])
        elif isinstance(v,list): print('  ',k,'%.3f±%.3f'%tuple(v))
        elif isinstance(v,float) and ('cov' in k or 'hub' in k or 'corr' in k): print('  ',k,'%.4f'%v)
