"""Layout-aware PDF bibliography labels; no annotations or paper IDs are inputs."""
from __future__ import annotations
import json, re, unicodedata
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

try:
    import pymupdf as fitz
except ImportError:
    import fitz

def norm(s):
    return ''.join(x for x in unicodedata.normalize('NFKD',str(s)).casefold() if x.isalnum())

def lines_from_pdf(pdf):
    with fitz.open(pdf) as doc:
        return [(pn, ss) for pn,page in enumerate(doc,1)
                for block in page.get_text('dict')['blocks'] if block['type']==0
                for line in block['lines'] if (ss:=[s for s in line['spans'] if s['text'].strip()])]

# Common numerical list conventions across publishers, including ACS (1).
_LABEL = re.compile(r"^\s*(?:\((\d{1,5})\)|\[(\d{1,5})\]|(\d{1,5})[.)]|(\d{1,5})(?=\s|$))\s*")

def candidate(spans, mode):
    if len(spans)>=2:
        s,t=spans[:2]
        label=unicodedata.normalize('NFKC',s['text']).strip()
        m=_LABEL.fullmatch(label)
        starts_author=re.match(r"\s*[^\W\d_]",t['text'],re.UNICODE)
        if m and starts_author and abs(s['bbox'][2]-t['bbox'][0])<=16:
            if s['size']<=.85*t['size'] or (mode=='general' and (not label.isdigit() or t['bbox'][0]-s['bbox'][2]>=1)):
                return int(next(v for v in m.groups() if v is not None)), ''.join(x['text'] for x in spans[1:])
    if mode=='general':
        # Distinguish explicit punctuation (including (1)) from bare integers.
        # Native PDF spans may split the label and text or omit spaces between them.
        line=unicodedata.normalize('NFKC',''.join(v['text'] for v in spans))
        m=_LABEL.match(line)
        if m:
            rest=line[m.end():].strip()
            if not rest or re.match(r"[^\W\d_]",rest,re.UNICODE):
                return int(next(v for v in m.groups() if v is not None)),rest
        if len(spans)>=2:
            # Plain label may be a separate same-font span with no encoded whitespace.
            label=unicodedata.normalize('NFKC',spans[0]['text']).strip()
            if label.isdigit() and len(label)<=5 and re.match(r"\s*[^\W\d_]",spans[1]['text'],re.UNICODE):
                return int(label),''.join(v['text'] for v in spans[1:])
    return None

def visual_lines_from_pdf(pdf):
    # Alternative reading order for two-column PDFs and label-only blocks.
    # Group baselines within each column and sort spans left-to-right.
    out=[]
    with fitz.open(pdf) as doc:
        for pn,page in enumerate(doc,1):
            column_lines=[[],[]];mid=(page.rect.x0+page.rect.x1)/2
            for b in page.get_text('dict')['blocks']:
                if b['type']!=0:continue
                for l in b['lines']:
                    spans=[sp for sp in l['spans'] if sp['text'].strip()]
                    if not spans:continue
                    col=0 if l['bbox'][0]<mid else 1
                    y=min(sp.get('origin',(0,sp['bbox'][3]))[1] for sp in spans)
                    column_lines[col].append((y,l['bbox'][0],spans))
            for col in column_lines:
                groups=[]
                for y,x,spans in sorted(col,key=lambda t:(t[0],t[1])):
                    if groups and abs(y-groups[-1][0])<=3.0:groups[-1][1].extend(spans)
                    else:groups.append([y,list(spans)])
                for _,spans in groups:out.append((pn,sorted(spans,key=lambda sp:sp['bbox'][0])))
    return out

def candidate_sequences(lines, mode, old):
    cs=[(i,page,*c) for i,(page,sp) in enumerate(lines) if (c:=candidate(sp,mode)) and c[0]>0]
    starts=[i for i,c in enumerate(cs) if c[2]==1]
    if mode=='general':starts += [i for i,c in enumerate(cs) if c[2] in (2,3) and i not in starts]
    # Most compact of longest consecutive sequences, plus gapped sequences.
    runs=[]
    for start in starts:
        for allow_gap in (False,True):
            run=[cs[start]]
            for x in cs[start+1:]:
                delta=x[2]-run[-1][2]
                if delta==1 or (allow_gap and 1<delta<=5 and x[2]<=max(20,len(old)*1.25)):
                    run.append(x)
            if len(run)>0:runs.append(run)
    runs.sort(key=lambda r:(len(r),-(r[-1][0]-r[0][0])),reverse=True)
    return runs[:4]

def refs_from_sequence(lines, run):
    out=[]
    for k,(i,page,label,text) in enumerate(run):
        end=run[k+1][0] if k+1<len(run) else len(lines)
        pieces=[text]
        for pg,sp in lines[i+1:end]:
            s=''.join(v['text'] for v in sp)
            if not s.strip():continue
            # Generic page-header/footer artifacts rather than bibliography text.
            if re.search(r'(?:Downloaded|[0-9]{1,2} (?:January|February|March|April|May|June|July|August|September|October|November|December) 20\d\d \d\d:\d\d)',s):continue
            if re.search(r'\bJ\.?\s*Appl\.?\s*Phys\.?\b.*(?:\d{6}[-–]\d+|\d{4}\))',s) and re.search(r'(?:\d{6}[-–]\d+)',s):continue
            pieces.append(s)
        out.append({'printed_index':label,'page':page,'raw':' '.join(pieces),'first_line':text})
    return out

def align(old,pdf):
    keys=defaultdict(set);src=[norm(e['raw']) for e in pdf]
    for k,s in enumerate(src):
        for n in (8,12,20,32):
            if len(s)>=n:keys[s[:n]].add(k)
    output=[];last=-1
    for e in old:
        raw=norm(e['raw']); ids=set()
        for n in (8,12,20,32):ids.update(keys.get(raw[:n],set()))
        ids.update(range(last+1,min(last+20,len(pdf))))
        candidates=[]
        for k in ids:
            if k<=last:continue
            s=src[k]
            if not s or not raw:continue
            if s==raw:score=prefix=1.0
            else:
                prefix=SequenceMatcher(None,s[:45],raw[:45],autojunk=False).ratio()
                if prefix<.70:continue
                score=SequenceMatcher(None,s,raw,autojunk=False).ratio()
            if score>=.84 and prefix>=.82:candidates.append((score,k,prefix))
        candidates.sort(reverse=True)
        if not candidates or (len(candidates)>1 and candidates[0][0]-candidates[1][0]<.025):
            output.append({'original_index':e['index'],'printed_index':None,'score':candidates[0][0] if candidates else 0,'raw':e['raw'],'reason':'ambiguous' if candidates else 'no_confident_match'});continue
        score,k,prefix=candidates[0];last=k
        output.append({'original_index':e['index'],'printed_index':pdf[k]['printed_index'],'score':round(score,5),'raw':e['raw'],'pdf_raw':pdf[k]['raw'],'reason':'matched'})
    return output

def recover(pdf, old):
    best=None; audit=[]
    def run_layout(lines,layout):
        nonlocal best
        seen=set()
        for mode in ('superscript','general'):
            runs=candidate_sequences(lines,mode,old)
            if not runs:
                audit.append({'layout':layout,'mode':mode,'candidate_runs':0});continue
            for run in runs:
                sig=tuple((c[0],c[2]) for c in run)
                if sig in seen:continue
                seen.add(sig)
                if len(run)<max(1,int(len(old)*.45)) or len(run)>max(5,int(len(old)*1.35)):
                    audit.append({'layout':layout,'mode':mode,'labels':len(run),'skipped':'implausible_length'});continue
                refs=refs_from_sequence(lines,run);mapped=align(old,refs)
                count=sum(r['printed_index'] is not None for r in mapped)
                audit.append({'layout':layout,'mode':mode,'first_page':refs[0]['page'],'last_page':refs[-1]['page'],'labels':len(refs),'max_label':refs[-1]['printed_index'],'aligned':count})
                quality=(count,sum(r['score'] for r in mapped if r['printed_index'] is not None),len(refs),-(run[-1][0]-run[0][0]))
                if best is None or quality>best[0]:best=(quality,refs,mapped,layout+'/'+mode)
                if count==len(old) and len(refs)==len(old):break
    run_layout(lines_from_pdf(pdf),'native')
    if best is None or best[0][0]<.90*len(old):run_layout(visual_lines_from_pdf(pdf),'visual')
    if best is None or best[0][0]<max(1,int(len(old)*.65)):
        count=best[0][0] if best else 0
        raise ValueError(f'No sufficiently confident printed bibliography alignment ({count}/{len(old)}). Candidate diagnostics: {audit}')
    quality,refs,mapped,mode=best
    return refs,mapped,{'mode':mode,'candidate_runs':audit,'printed_label_count':len(refs),'printed_label_max':max(r['printed_index'] for r in refs),'grobid_entries':len(old),'aligned_entries':quality[0],'unassigned_entries':len(old)-quality[0]}

def write_labelled_bibliography(pdf,bibliography,output_path):
    """Called by Tabulus' normal Step 4 pipeline. Retain all original entries in audit."""
    output_path=Path(output_path);output_path.parent.mkdir(parents=True,exist_ok=True)
    payload=bibliography.to_dict(); old=payload['entries']
    def write(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    write(output_path.with_name('grobid_bibliography.json'),payload)
    try:
        refs,alignment,summary=recover(pdf,old)
    except Exception:
        lines=lines_from_pdf(pdf)
        # Prefer evidence around GROBID reference-prefix anchors, independent of gold.
        raw_prefixes={norm(x['raw'])[:20] for x in old if len(norm(x['raw']))>=20}
        hits=[]
        for i,(page,sp) in enumerate(lines):
            txt=norm(''.join(v['text'] for v in sp))
            if any(k in txt[:80] for k in raw_prefixes):hits.append(i)
        idx={j for i in hits for j in range(max(0,i-2),min(len(lines),i+4))}
        if not idx:idx=set(range(max(0,len(lines)-2000),len(lines)))
        write(output_path.with_name('label-layout-diagnostic.json'),[{'page':lines[i][0],'spans':[{k:v[k] for k in ('text','size','bbox') if k in v} for v in lines[i][1]]} for i in sorted(idx)])
        raise
    lookup={r['original_index']:r['printed_index'] for r in alignment if r['printed_index'] is not None}
    entries=sorted(({**e,'index':lookup[e['index']],'original_grobid_index':e['index']} for e in old if e['index'] in lookup),key=lambda e:e['index'])
    assert len(entries)==len({e['index'] for e in entries})
    write(output_path.with_name('label_alignment.json'),{'summary':summary,'pdf_entries':refs,'alignment':alignment})
    write(output_path,{**payload,'bibliography_count':len(entries),'index_semantics':'printed PDF bibliography labels','printed_label_max':summary['printed_label_max'],'entries':entries})
    return output_path
