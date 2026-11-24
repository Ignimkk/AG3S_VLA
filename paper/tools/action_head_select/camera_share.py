import importlib.util, sys, pathlib, numpy as np, json
spec=importlib.util.spec_from_file_location('a','/mnt/dev/AG3S_VLA/paper/tools/action_head_select/analyze.py'); A=importlib.util.module_from_spec(spec); sys.modules['a']=A; spec.loader.exec_module(A)
FEAT=pathlib.Path('/mnt/dev/AG3S_VLA-storage/results/benchmark/20261113_110ae677_sdm-action-head-attn')
L=A.load_pool(FEAT, A.POOL_L, with_gt=True)
for e in L: e['split']='cal' if e['task'] in A.L_CAL_TASKS else 'eval'
U={'L12H3':('last',12,3),'L8H2':('last',8,2)}
share={k:{'pre':[], 'post':[]} for k in U}
ident={k:{c:[] for c in A.G.CAMS} for k in U}
shareall={'pre':[], 'post':[]}
for e in L:
    obs,M,S=A.attn_maps(e)          # S [n,2,18,8,2]
    tc=e['event']['t_c']
    for i,t in enumerate(obs):
        ph='pre' if (tc is None or t<tc) else 'post'
        for k,u in U.items():
            p,l,h=A.unit_index(u); s=S[i,p,l,h]; share[k][ph].append(s[0]/s.sum())
        s=S[i,0].sum((0,1)); shareall[ph].append(s[0]/s.sum())
    if e['split']!='eval': continue
    pos={t:i for i,t in enumerate(obs)}
    for t,cams in e['gt'].items():
        if t not in pos or not (tc is None or t<tc): continue
        for ci,cam in enumerate(A.G.CAMS):
            cnt=cams[cam]
            if cnt.get(e['target'],np.zeros(256)).sum()<A.MIN_PX: continue
            names=sorted(cnt); maj=np.array(names)[np.stack([cnt[n] for n in names]).argmax(0)]
            for k,u in U.items():
                p,l,h=A.unit_index(u)
                ident[k][cam].append(maj[int(M[pos[t],p,l,h,ci].argmax())]==e['target'])
out={'head_share_of_image_attention(head/(head+wrist))':{k:{ph:[round(float(np.mean(v)),3),len(v)] for ph,v in d.items()} for k,d in share.items()},
     'all_units_last_mean_head_share':{ph:round(float(np.mean(v)),3) for ph,v in shareall.items()},
     'eval_identity_by_camera':{k:{c:[round(float(np.mean(v)),3),len(v)] for c,v in d.items()} for k,d in ident.items()}}
print(json.dumps(out,indent=1))
