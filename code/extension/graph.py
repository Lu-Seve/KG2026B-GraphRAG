"""Offline public graph retrieval. No patient table is opened by this module."""
from collections import defaultdict, Counter
import csv, hashlib, json, sys, time, re
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT/'graphs/extension/qwen'
SHA = '88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342'


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def retrieve(edges, names, anchors, arm, meta):
    adj, degree = defaultdict(set), Counter()
    with edges.open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            x, y = row['x_name'], row['y_name']
            if x != y:
                adj[x].add((row['relation'], y))
                degree.update([x,y])
    def expand(x):
        return sorted(adj[x], key=lambda z:(degree[z[1]], z[1], z[0]))[:32]
    out = {}
    trunc = 0
    for x in names:
        first = [(x,r,y) for r,y in expand(x)]
        second = [] if arm=='D' else [p+(s,z) for p in first for s,z in expand(p[-1]) if z!=x]
        paths = first + second
        if arm=='F':
            paths = tree_pcst(paths,x)
        paths.sort(key=lambda p:(p[-1] not in anchors,degree[p[2]],-len(p),p))
        trunc += int(len(paths)>8 or len(adj[x])>32 or
                     (arm!='D' and any(len(adj[p[2]])>32 for p in first)))
        out[x] = paths[:8] or [(x,)]
    all_paths = [p for v in out.values() for p in v]
    meta.update(starts=len(names), paths=sum(len(p)>1 for p in all_paths),
                two_hop_paths=sum(len(p)==5 for p in all_paths),
                two_hop_start_rate=sum(any(len(p)==5 for p in v) for v in out.values())/max(len(names),1),
                truncated_start_rate=trunc/max(len(names),1),
                singleton_starts=sum(len(v[0])==1 for v in out.values()),
                path_digest=hashlib.sha256(json.dumps(out,sort_keys=True).encode()).hexdigest())
    return out


def tree_pcst(paths,root):
    """Exact rooted prize-collecting subtree on directed path unfolding before top-k."""
    def tokens(x):
        s=' '+re.sub(r'\W+', ' ', x.lower())+' '
        return {s[i:i+3] for i in range(len(s)-2)}
    query=tokens(root)
    gains=Counter()
    for p in sorted(paths,key=len,reverse=True):
        t=tokens(p[-1])
        gains[p]+=len(query&t)/max(1,len(query|t))**0.5 - .05
        gains[p[:-2]]+=max(0,gains[p])
    return [p for p in paths if gains[p]>0 and gains[p[:3]]>0]


def distmult(folder, paths):
    # Local checkpoint written by the baseline pipeline includes NumPy RNG state.
    ck=torch.load(folder/'PrimeKG-DistMult-last.pt',map_location='cpu',weights_only=False)
    assert ck['epoch']==50
    def vector(v,i):
        name='rel' if i%2 else 'ent'
        idx=ck['relation2id' if i%2 else 'entity2id'][v]
        return ck['model_state_dict'][name+'_emb.weight'][idx].numpy()
    return {p:np.mean([vector(v,i) for i,v in enumerate(p)],axis=0) for p in paths}


def encode(paths, graph_hash, meta):
    assert digest(MODEL/'model.safetensors')==SHA
    key=graph_hash+SHA+''.join(digest(MODEL/f) for f in ['config.json','tokenizer.json','tokenizer_config.json'])+'last128-v1'
    cache=MODEL.parent/'cache'/hashlib.sha256(key.encode()).hexdigest()
    cache.mkdir(parents=True,exist_ok=True)
    def item(p):
        return cache/(hashlib.sha256(json.dumps(p).encode()).hexdigest()+'.npz')
    vectors={}
    tokens={}
    for p in paths:
        file=item(p)
        if file.exists():
            with np.load(file) as data:
                vectors[p]=data['vector']
                tokens[p]=int(data['tokens'])
    missing=[p for p in paths if p not in vectors]
    meta.update(cache_hits=len(vectors),cache_misses=len(missing),cache_id=cache.name,
                model_sha256=SHA)
    if missing:
        sys.path.insert(0,str(ROOT/'.extlib'))
        from transformers import AutoTokenizer, AutoModel
        tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
        tok.padding_side='right'
        model=AutoModel.from_pretrained(MODEL,local_files_only=True,torch_dtype=torch.float16).eval().cuda()
        meta['parameters']=sum(p.numel() for p in model.parameters())
        with torch.inference_mode():
            for i in range(0,len(missing),16):
                batch=missing[i:i+16]
                texts=[''.join(v if j%2==0 else f' --[{v}]--> ' for j,v in enumerate(p)) for p in batch]
                inputs=tok(texts,padding=True,truncation=True,max_length=128,return_tensors='pt').to('cuda')
                lens=inputs.attention_mask.sum(1)
                h=model(**inputs,use_cache=False).last_hidden_state
                values=h[torch.arange(len(batch),device='cuda'),lens-1].float().cpu().numpy()
                assert np.isfinite(values).all()
                for p,v,n in zip(batch,values,lens.tolist()):
                    vectors[p]=v
                    tokens[p]=n
                    tmp=item(p).with_suffix('.tmp.npz')
                    np.savez(tmp,vector=v,tokens=n)
                    tmp.replace(item(p))
        meta['encoder_peak_bytes']=torch.cuda.max_memory_allocated()
        del model,h,inputs
        torch.cuda.empty_cache()
    meta.update(tokens_unique=sum(tokens.values()),tokens_computed=sum(tokens[p] for p in missing))
    return vectors


def prepare(cohort, arm, entities, output, anchors):
    start=time.perf_counter()
    assert arm in ('C','D','E','F')
    folder=ROOT/'graphs/refined'/cohort
    edges=folder/'edges.csv'
    names=sorted(set(entities))
    anchors=set(anchors)
    meta=dict(cohort=cohort,arm=arm,graph_hash=digest(edges),
              anchors_hash=hashlib.sha256(json.dumps(sorted(anchors)).encode()).hexdigest())
    assert meta['graph_hash']==json.loads((folder/'refinement_config.json').read_text())['edges_sha256']
    selected=retrieve(edges,names,anchors,arm,meta)
    meta['retrieve_seconds']=time.perf_counter()-start
    unique=sorted({p for v in selected.values() for p in v})
    vectors=distmult(folder,unique) if arm=='E' else encode(unique,meta['graph_hash'],meta)
    out={x:np.mean([vectors[p] for p in paths],axis=0) for x,paths in selected.items()}
    assert all(np.isfinite(v).all() for v in out.values())
    meta['total_seconds']=time.perf_counter()-start
    Path(output).mkdir(parents=True,exist_ok=True)
    (Path(output)/'retrieval.json').write_text(json.dumps(meta,indent=2))
    return out
