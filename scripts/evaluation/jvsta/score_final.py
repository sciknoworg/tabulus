"""Independent scoring of unified production exports (gold used here only)."""
import csv,json,re,unicodedata,sys
csv.field_size_limit(sys.maxsize)
from collections import Counter,defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from run_jvsta import read,write,csv_out,ADAPTERS
FIELDS=['doi','title','authors','year','venue']
META_FIELDS={'doi':'tabulus_canonical_dois','title':'tabulus_canonical_titles','authors':'tabulus_canonical_authors','year':'tabulus_canonical_years','venue':'tabulus_canonical_venues'}
REF='tabulus_reference_indices'; RAW='tabulus_raw_references'

def normcell(v): return ' '.join(unicodedata.normalize('NFC',str(v or '')).replace('\ufeff','').split())

def normbib(v): return ''.join(c for c in unicodedata.normalize('NFKC',str(v or '')).casefold() if c.isalnum())

def doi(v): return re.sub(r'^(https?://(?:dx\.)?doi\.org/|doi:\s*)','',str(v or '').strip().casefold()).rstrip('.')

def flatten(v): return ' '.join(map(str,v)) if isinstance(v,list) else str(v or '')

def field_agreement(f,a,b):
    if f=='doi': return bool(doi(a)) and doi(a)==doi(b)
    if f=='year': return a is not None and str(a)==str(b)
    if f=='title':
        x,y=normbib(a),normbib(b)
        return bool(x and y) and SequenceMatcher(None,x,y,autojunk=False).ratio()>=.95
    # Deliberately strict normalized string agreement; authors/venue can differ by format.
    return bool(normbib(flatten(a))) and normbib(flatten(a))==normbib(flatten(b))

def field_present(f,a): return bool(doi(a)) if f=='doi' else (a is not None and str(a)!='' if f=='year' else bool(normbib(flatten(a))))

def percent(n,d):return 100*n/d if d else None

def prf(tp,g,p):
    return {'precision':percent(tp,p),'recall':percent(tp,g),'f1':percent(2*tp,g+p)}

def prod_key(paper,key):
    prefix,n=key.rsplit('_',1); n=int(n)
    return f'{prefix}_{n+2 if paper=="Miikkulainen_2013" and n>=18 else n:03d}'

def source_map(g,p,records):
    # Existing one-to-one gold Step 6 alignment, then unique normalized exact raw strings.
    m={}; rev={}; methods={}; audit=Counter(); min_similarity=1.0; examples=[]
    for r in records:
        gi,pi=int(r['gold_index']),int(r['step4_index'])
        assert gi in g and pi in p and gi not in rev and pi not in m
        assert r['raw_reference']==g[gi], (gi,pi,'gold crosswalk raw mismatch')
        ng,np=normbib(g[gi]),normbib(p[pi]); sim=SequenceMatcher(None,ng,np,autojunk=False).ratio()
        audit['crosswalk_exact_normalized']+=ng==np
        min_similarity=min(min_similarity,sim)
        if sim<.90: examples.append({'gold_index':gi,'step4_index':pi,'raw_similarity':sim,'gold':g[gi],'actual':p[pi]})
        m[pi]=gi;rev[gi]=pi;methods[pi]='source-derived step6 one-to-one crosswalk'
    a,b=defaultdict(list),defaultdict(list)
    for i,raw in g.items(): a[normbib(raw)].append(i)
    for i,raw in p.items(): b[normbib(raw)].append(i)
    for text,ids in b.items():
        j=a.get(text,[])
        if text and len(ids)==len(j)==1 and ids[0] not in m and j[0] not in rev:
            pi,gi=ids[0],j[0]; m[pi]=gi;rev[gi]=pi;methods[pi]='unique normalized exact bibliography string'
            audit['additional_exact']+=1
    audit.update({'gold_entries':len(g),'production_entries':len(p),'crosswalk':len(records),'mapped':len(m),'unmapped_actual_entries':len(p)-len(m)})
    return m,methods,{**audit,'minimum_crosswalk_raw_similarity':min_similarity,'crosswalk_low_similarity_examples':examples}

def parse_grid(rows,columns,header,refcol,context):
    n=len(columns); assert rows and len(rows[0])>n
    width=len(rows[0])-n; assert all(len(r)==width+n for r in rows),context
    if header is not None: assert rows[header][width:]==columns,context
    assert isinstance(refcol,int) and 0<=refcol<width,(context,refcol,width)
    physical=[r[:width] for r in rows]; data=[]
    for i,r in enumerate(rows):
        if i==header:continue
        arrays={k:json.loads(v or '[]') for k,v in zip(columns,r[width:])}
        indices=arrays[REF]; assert all(isinstance(j,int) for j in indices),(context,i,indices)
        for k in [RAW,*META_FIELDS.values()]:assert len(arrays[k])==len(indices),(context,i,k)
        if 'tabulus_resolution_statuses' in arrays: assert len(arrays['tabulus_resolution_statuses'])==len(indices),(context,i)
        signature=tuple(normcell(v) for j,v in enumerate(r[:width]) if j!=refcol)
        vals=[{'index':idx,'raw':arrays[RAW][k],**{f:arrays[col][k] for f,col in META_FIELDS.items()}, 'status': arrays.get('tabulus_resolution_statuses',['gold']*len(indices))[k]} for k,idx in enumerate(indices)]
        data.append({'i':i,'signature':signature,'links':vals})
    return physical,data

def align_exact(g,p):
    # Order-preserving maximum exact row matching. No reference value or metadata used.
    # All-empty science rows cannot identify an observation. Resolve ties by earliest match.
    a,b=[r['signature'] for r in g],[r['signature'] for r in p]
    n,m=len(a),len(b); d=[[0]*(m+1) for _ in range(n+1)]
    for i in range(n-1,-1,-1):
        for j in range(m-1,-1,-1):
            v=1+d[i+1][j+1] if any(a[i]) and a[i]==b[j] else 0
            d[i][j]=max(v,d[i+1][j],d[i][j+1])
    pairs=[];i=j=0
    while i<n and j<m:
        if any(a[i]) and a[i]==b[j] and d[i][j]==1+d[i+1][j+1]:
            pairs.append((g[i],p[j]));i+=1;j+=1
        elif d[i][j+1]>=d[i+1][j]:j+=1
        else:i+=1
    return pairs

def link_counts(g,p,m,actual_bib):
    c=Counter(); examples=[]
    c['gold_rows']=sum(any(r['signature']) for r in g)
    c['pred_rows']=sum(any(r['signature']) for r in p)
    c['gold_links']=sum(len(r['links']) for r in g);c['pred_links']=sum(len(r['links']) for r in p)
    c['gold_links_empty_science']=sum(len(r['links']) for r in g if not any(r['signature']))
    for r in g:
        for l in r['links']:
            for f in FIELDS: c[f'{f}_gold']+=field_present(f,l[f])
    for r in p:
        for l in r['links']:
            idx=l['index']; assert l['raw']==actual_bib[idx],(idx,l['raw'],actual_bib.get(idx))
            c['mapped_predicted_links']+=idx in m
            c['position_identity_agree']+=m.get(idx)==idx
            c['pred_resolved_links']+=l['status'] in {'validated_with_doi','validated_without_doi'}
    for a,b in align_exact(g,p):
        c['matched_rows']+=1
        ng=Counter(x['index'] for x in a['links']); np=Counter(x['index'] for x in b['links'])
        c['numeric_tp']+=sum((ng&np).values()); c['gold_links_matched_rows']+=sum(ng.values()); c['pred_links_matched_rows']+=sum(np.values())
        gold_by_ref=defaultdict(list)
        for gl in a['links']: gold_by_ref[gl['index']].append(gl)
        for pl in b['links']:
            mapped=m.get(pl['index']); candidates=gold_by_ref.get(mapped,[])
            if not candidates: continue
            gl=candidates.pop(0);c['link_tp']+=1
            for f in FIELDS:
                if field_present(f,gl[f]):
                    c[f'{f}_attached_gold']+=1
                    c[f'{f}_matched']+=field_agreement(f,gl[f],pl[f]) and pl['status'] in {'validated_with_doi','validated_without_doi'}
    return c
def csv_grid(path):
    with open(path,encoding='utf-8-sig',newline='') as f:return list(csv.reader(f))

def score(runs,new,gold,out):
    rows=[];audits=[]
    for paper,nfrags,nlinks in [('Miikkulainen_2013',44,4384),('Puurunen_2005',13,1579)]:
        g=gold/paper; prior=runs/'ALD'/paper; pr=new/'ALD'/paper
        gold_bib={int(x['nr']):x['ref'] for x in read(g/'step4_bibliography'/'gold.json')}
        original={int(x['index']):x['raw'] for x in read(prior/'step4'/'bibliography.json')['entries']}
        records=read(g/'step6_reference_resolution'/'gold.json')['records']
        # Crosswalk is based on the original raw GROBID identity. The fresh
        # GROBID extraction may contain reordered entries: establish identity
        # using unique normalized raw strings rather than positional labels.
        om,_,_=source_map(gold_bib,original,records)
        by_old=defaultdict(list);by_gold=defaultdict(list)
        for i,r in original.items():by_old[normbib(r)].append(i)
        for i,r in gold_bib.items():by_gold[normbib(r)].append(i)
        b={int(x['index']):x['raw'] for x in read(pr/'step4'/'bibliography.json')['entries']};m={};used=set()
        for j,raw in b.items():
            prev=by_old[normbib(raw)]
            k=om.get(prev[0]) if len(prev)==1 else None
            if k is None and len(by_gold[normbib(raw)])==1:k=by_gold[normbib(raw)][0]
            if k is not None and k not in used:m[j]=k;used.add(k)
        gold5=read(g/'step5_reference_matching'/'gold.json');gold7=read(g/'step7_resolved_tables'/'gold.json');saved={}
        for t in gold7['tables']:
            _,gg=parse_grid(csv_grid(g/'step7_resolved_tables'/t['gold_csv']),gold7['quality_columns'],t['header_row_index'],t['reference_column_index'],t['table_key']);saved[t['table_key']]=gg
        assert len(saved)==nfrags and sum(len(r['links']) for gg in saved.values() for r in gg)==nlinks
        gold_numbers=[idx for t in gold5['tables'] for c in t['citation_cells'] for idx in c['bibliography_indices']]
        audits.append({'paper':paper,'gold_entries':len(gold_bib),'aligned_entries':len(b),'verified_index_matches':sum(i==j for i,j in m.items()),'verified_index_disagreements':sum(i!=j for i,j in m.items()),'unverified_entries':len(b)-len(m),'gold_citation_occurrences':len(gold_numbers),'correct_gold_citation_associations':sum(m.get(i)==i for i in gold_numbers),'missing_gold_citation_associations':sum(i not in b for i in gold_numbers),'unknown_gold_citation_associations':sum(i in b and i not in m for i in gold_numbers),'wrong_gold_citation_associations':sum(i in m and m[i]!=i for i in gold_numbers)})
        for adapter in ADAPTERS:
            folder=pr/'step7'/adapter;manifest=read(folder/'resolved_tables.json');byfile={Path(t['resolved_csv']).name:t for t in manifest['tables']}
            for key,gg in saved.items():
                fn=prod_key(paper,key)+'_resolved.csv';t=byfile.get(fn)
                pred=[]
                if t is not None:
                    _,pred=parse_grid(csv_grid(folder/fn),manifest['enrichment_columns'],t['header_row_index'],t['reference_column_index'],fn)
                rows.append({'paper':paper,'adapter':adapter,'gold_key':key,'available':int(t is not None),**link_counts(gg,pred,m,b)})
    summary=[]
    for adapter in ADAPTERS:
        for scope in ('Miikkulainen_2013','Puurunen_2005','overall'):
            rr=[r for r in rows if r['adapter']==adapter and (scope=='overall' or r['paper']==scope)];c=Counter()
            for r in rr:c.update({k:v for k,v in r.items() if isinstance(v,int)})
            rec={'adapter':adapter,'scope':scope,'fragments':len(rr),'exports':c['available'],**c}
            for key,tp in [('numeric','numeric_tp'),('link','link_tp')]:rec.update({f'{key}_{k}':v for k,v in prf(c[tp],c['gold_links'],c['pred_links']).items()})
            for field in FIELDS:rec[field+'_e2e_recall']=percent(c[field+'_matched'],c[field+'_gold'])
            summary.append(rec)
    csv_out(out/'step7-per-fragment.csv',rows);csv_out(out/'step7-summary.csv',summary);csv_out(out/'step4-index-audit.csv',audits)
    return audits,summary
