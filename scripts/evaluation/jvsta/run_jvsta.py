#!/usr/bin/env python3
"""Unified JVSTA Steps 4–7 run, using the same patched Tabulus code on every paper.
No gold is read until all production processing finishes. Original run folders
and installed checkout are read-only. Uses actual Tabulus Step 4/5/7 functions.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, re, shutil, subprocess, sys, traceback, zipfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

ADAPTERS='chandra deepseek-ocr-2 dolphin-v2 dots-mocr glm-ocr granite-vision-table hunyuanocr-1-5 internvl3-5-8b monkeyocrv2-b-parsing nanonets-ocr-s nemotron-parse-v1-2 nuextract3 paddleocr-vl rapidocr-tableformer tesseract-tatr trivia'.split()

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');return p

def replace_once(src,old,new,path):
    if src.count(old)!=1:raise RuntimeError(f'Unsupported local Tabulus source version at {path}: expected exactly one matching code block. No source checkout modified.')
    return src.replace(old,new,1)

SAFE_NUMERIC='''
# Full endpoints are checked before the legacy numeric lexer can split them.
# Limit applies per range, not to the total bibliography or citation list.
import os as _range_os
MAX_CITATION_RANGE = int(_range_os.environ.get("TABULUS_MAX_CITATION_RANGE", "500"))
if MAX_CITATION_RANGE < 1:
    raise ValueError("TABULUS_MAX_CITATION_RANGE must be positive")
_FULL_RANGE = re.compile(r"(?<![0-9])([0-9]+)\\s*[-–—−]\\s*([0-9]+)(?![0-9])")

def _guard_numeric_ranges(text, cap):
    rejected = []
    def guard(m):
        a, b = map(int, m.groups())
        if a < 1 or b > cap or a > b or b-a+1 > MAX_CITATION_RANGE:
            rejected.append("rejected_range:"+m.group(0))
            return ","
        return f"{a}-{b}"
    # Apply to numeric citation syntax, not years/DOIs in arbitrary prose.
    normalized = text.replace("—", "-").replace("−", "-")
    if _looks_like_numeric_only_sequence(normalized):
        result = _FULL_RANGE.sub(guard, normalized)
    else:
        result = SQUARE_BRACKET_NUMERIC_GROUP_PATTERN.sub(lambda m: "["+_FULL_RANGE.sub(guard,m.group(1))+"]", normalized)
    # Never split an overlong concatenated digit token into shorter indices.
    if _looks_like_numeric_only_sequence(result):
        def long_token(m):
            rejected.append("invalid_numeric_token:"+m.group(0)); return ","
        result=re.sub(r"(?<![0-9])[0-9]{6,}(?![0-9])",long_token,result)
    return result, list(dict.fromkeys(rejected))

'''

def install(repo, destination):
    src=repo/'src/tabulus'; dest=destination/'src/tabulus'
    if not src.is_dir():raise FileNotFoundError(src)
    if destination.exists():raise FileExistsError(destination)
    shutil.copytree(src,dest,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy2(Path(__file__).with_name('printed_labels.py'),dest/'bibliography/printed_labels.py')
    path=dest/'bibliography/pipeline.py'; s=path.read_text()
    s=replace_once(s,'return write_bibliography_json(bibliography, output_path)','from tabulus.bibliography.printed_labels import write_labelled_bibliography\n    return write_labelled_bibliography(pdf_path, bibliography, output_path)',path);path.write_text(s)
    path=dest/'reference_matching/matching.py'; s=path.read_text()
    s=replace_once(s,'def match_reference_value(\n',SAFE_NUMERIC+'def match_reference_value(\n',path)
    s=replace_once(s,'    bibliography: Sequence[BibliographyEntry],\n) -> ReferenceValueMatch:', '    bibliography: Sequence[BibliographyEntry],\n    *, max_reference_index: int | None = None,\n) -> ReferenceValueMatch:',path)
    s=replace_once(s,'    numeric_tokens = extract_numeric_reference_tokens(text)\n    if numeric_tokens:', '    cap = max_reference_index if max_reference_index is not None else max(by_index, default=0)\n    guarded, rejected = _guard_numeric_ranges(text, cap)\n    numeric_tokens = extract_numeric_reference_tokens(guarded)\n    if numeric_tokens or rejected:',path)
    s=replace_once(s,'        unmatched: list[str] = []\n        for token in numeric_tokens:', '        unmatched: list[str] = list(rejected)\n        for token in numeric_tokens:',path)
    s=replace_once(s,'tokens=tuple(numeric_tokens),\n            unmatched_tokens=tuple(unmatched),','tokens=tuple(numeric_tokens + rejected),\n            unmatched_tokens=tuple(unmatched),',path)
    s=s.replace('NUMERIC_POSITION_METHOD = "numeric_position"','NUMERIC_POSITION_METHOD = "printed_bibliography_index"');path.write_text(s)
    path=dest/'reference_matching/pipeline.py'; s=path.read_text()
    s=replace_once(s,'"1-based bibliography position in normalized GROBID TEI order"','"printed PDF bibliography index"',path)
    s=replace_once(s,'    bibliography: tuple[BibliographyEntry, ...],\n) -> dict[str, Any]:','    bibliography: tuple[BibliographyEntry, ...],\n    max_reference_index: int | None = None,\n) -> dict[str, Any]:',path)
    s=replace_once(s,'value_match = match_reference_value(value, bibliography)','value_match = match_reference_value(value, bibliography, max_reference_index=max_reference_index)',path)
    s=replace_once(s,'    bibliography = _load_bibliography(Path(bibliography_path))','    bibliography = _load_bibliography(Path(bibliography_path))\n    max_reference_index = _load_json_object(Path(bibliography_path), label="Bibliography artifact").get("printed_label_max")',path)
    s=replace_once(s,'_match_table(table, reconstruction_dir, bibliography)','_match_table(table, reconstruction_dir, bibliography, max_reference_index)',path)
    path.write_text(s)
    # Cache-only diagnostics retain an explicit non-resolved state rather than a false rejection.
    path=dest/'resolved_export/export.py'
    if path.exists():
        s=path.read_text(); s=replace_once(s,'    "rejected",\n}','    "rejected",\n    "not_resolved",\n}',path);path.write_text(s)
    import compileall
    if not compileall.compile_dir(dest,quiet=1):raise RuntimeError('Patched software failed compilation')
    return destination/'src'

def one(paths, context, optional=False):
    paths=sorted(set(paths))
    if len(paths)==1:return paths[0]
    if not paths and optional:return None
    raise RuntimeError(f'{context}: expected one artifact, found {len(paths)}: {paths[:8]}')

def pdf_for(p):
    exact=p/(p.name+'.pdf')
    return exact if exact.is_file() else one(p.glob('*.pdf'),str(p)+' source PDF')

def relocate_selected(p,adapter,sel,target):
    d=read(sel); base=Path(d.get('reconstruction_dir','')); run=sel.parent.name
    if not base.is_absolute():base=sel.parent/base
    candidates=list((p/'step2'/adapter).rglob('parsed'))
    def resolve(value):
        if not value:return value
        v=Path(value); direct=v if v.is_absolute() else base/v
        if direct.is_file():return str(direct.resolve())
        # Match the source basename within the exact adapter/run, not across papers.
        paths=[q for q in (p/'step2'/adapter).rglob(v.name) if q.is_file() and q.parent.name==v.parent.name]
        same=[q for q in paths if run in q.parts]
        return str(one(same or paths,f'{p.name}/{adapter}/{v}').resolve())
    for t in d['tables']:
        for key in ('source_parsed','source_prediction'):
            if t.get(key):t[key]=resolve(t[key])
    d['reconstruction_dir']=str((p/'step2'/adapter).resolve())
    return write(target,d)

def reindex(obj,old,new):
    if isinstance(obj,dict):return {k:new if k=='reference_index' and v==old else reindex(v,old,new) for k,v in obj.items()}
    if isinstance(obj,list):return [reindex(v,old,new) for v in obj]
    return obj

def resolution_registry(p,out,bib,match_paths,src,cache_only):
    total=set();
    for path in match_paths:
        for t in read(path)['matched_tables']:
            for m in t['matches']:
                total.update(m['matched_reference_indices'])
    oldfile=one((p/'step6').rglob('reference_resolution.json'),f'{p.name} Step 6 cache',optional=True)
    old=read(oldfile) if oldfile else {'schema_version':1,'entries':[]}
    byraw=defaultdict(list)
    for record in old['entries']:byraw[record['resolution']['raw_reference']].append(record)
    for prior_root in ('jvsta-unified-final','jvsta-unified-run'):
        prior=Path.home()/prior_root/'tabulus-runs'/p.parent.name/p.name/'step6'/'references'/'reference_resolution.json'
        if prior.is_file():
            for record in read(prior)['entries']:
                raw=record['resolution']['raw_reference']
                if raw not in byraw and record['resolution']['status'] in {'validated_with_doi','validated_without_doi','rejected'}:byraw[raw].append(record)
    entries={x['index']:x for x in read(bib)['entries']}; registry={}
    for j in total:
        raw=entries[j]['raw']; choices=byraw[raw]
        if len(choices)==1:
            prior=choices[0]; registry[j]=reindex(prior,prior['resolution']['reference_index'],j)
    missing=sorted(total-set(registry)); stats={'linked_unique':len(total),'cached':len(registry),'newly_resolved':0,'unresolved_cache_misses':0}
    print(f'{p.name}: {len(total)} linked references, {len(registry)} exact-raw cached, {len(missing)} new records',flush=True)
    if missing and not cache_only:
        # Actual Step 6 CLI, limited to missing identities, with original project
        # CORЕ/Crossref/LLM credentials inherited from user's environment.
        missing_path=write(out/'step6'/'missing_reference_matches.json',{'matched_tables':[{'matches':[{'matched_reference_indices':missing,'is_header':False}]}]})
        fresh=out/'step6'/'new-resolution'; fresh.mkdir(parents=True,exist_ok=True)
        fresh_path=fresh/'references'/'reference_resolution.json'
        if not fresh_path.is_file():
            env={**os.environ,'PYTHONPATH':str(src)+os.pathsep+os.environ.get('PYTHONPATH','')}
            cmd=[sys.executable,'-m','tabulus.cli','resolve-references','--bibliography',str(bib),'--reference-matches',str(missing_path),'--out',str(fresh)]
            log_path=out/'step6'/'new-resolution.log'
            with open(log_path,'w') as log:process=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
            if process.returncode:
                tail='\n'.join(log_path.read_text(errors='replace').splitlines()[-12:])
                for key,value in os.environ.items():
                    if re.search(r'(?:KEY|TOKEN|PASSWORD|SECRET)',key,re.I) and len(value)>=5:tail=tail.replace(value,'[REDACTED]')
                raise RuntimeError(f'Step 6 resolver failed ({process.returncode}):\n{tail}')
        for row in read(fresh_path)['entries']:
            r=row['resolution']; idx=r['reference_index']
            assert idx in missing and r['raw_reference']==entries[idx]['raw'];registry[idx]=row
        stats['newly_resolved']=len(registry)-stats['cached']
        if set(registry)!=total:raise RuntimeError(f'Step 6 did not return all newly linked indices: {sorted(total-set(registry))}')
    if cache_only:
        for idx in missing:
            registry[idx]={'resolution':{'reference_index':idx,'raw_reference':entries[idx]['raw'],'status':'not_resolved','canonical_doi':'','canonical_title':'','canonical_authors':[],'canonical_year':None,'canonical_venue':'','source':'','confidence':None,'reason':'No exact-raw cached resolution; new queries disabled.'}}
        stats['unresolved_cache_misses']=len(missing)
    d={'schema_version':old.get('schema_version',1),'resolution_count':len(registry),'status_counts':dict(Counter(x['resolution']['status'] for x in registry.values())),'llm_adjudicated_count':sum(bool(x.get('first_llm_response') or x.get('second_llm_response')) for x in registry.values()),'retry_count':sum(bool(x.get('retry_used')) for x in registry.values()),'entries':[registry[j] for j in sorted(registry)],'run_summary':stats}
    return write(out/'step6'/'references'/'reference_resolution.json',d),stats

def continuation_index(p,adapter,mp):
    oldmanifest=p/'step7'/adapter/'resolved_tables.json'
    if not oldmanifest.is_file():return False,None
    old=read(oldmanifest)
    if not old.get('merge_continuations') and not old.get('continuation_groups'):return False,None
    indexes=list((p/'step1').rglob('tables_index.json'))
    if len(indexes)==1 and not old.get("continuation_groups"):return True,indexes[0]
    # If Step 1 index was not exported to the released run directory, preserve
    # the explicit continuation topology in the archived Step 7 manifest.
    # This never infers new groups from table contents.
    ids={t['table_id'] for t in read(mp)['matched_tables']}; parents={};roots={}
    for group in old.get('continuation_groups',[]):
        seq=group.get('physical_table_ids',[])
        if not seq:continue
        root=group['root_table_id']
        if seq[0]!=root:raise ValueError(f'Invalid archived continuation root: {p.name}/{adapter}')
        ids.update(seq)
        for parent,child in zip(seq,seq[1:]):
            if child in parents and parents[child]!=parent:raise ValueError('Conflicting old continuation topology')
            parents[child]=parent;roots[child]=root
    records=[]
    for tid in sorted(ids):
        child=tid in parents
        records.append({'table_id':tid,'continuation':{'is_continuation':child,'continued_from_table_id':parents.get(tid),'continuation_root_table_id':roots.get(tid,tid),'printed_table_label':None,'evidence':'explicit_caption' if child else None,'link_status':'linked' if child else 'not_continuation'}})
    idx=write(mp.parent/'continuation_index.json',{'source':'existing validated Step 7 physical continuation groups from Step 1','tables':records})
    return True,idx

def metrics(p,adapter,m):
    rows=[]; flags=[]
    for t in read(m)['matched_tables']:
        records=[r for r in t['matches'] if not r.get('is_header')]
        matched=sum(sum(str(v.get('method',''))=='printed_bibliography_index' for v in r['match_provenance']) for r in records)
        total_links=sum(len(r['matched_reference_indices']) for r in records)
        # Count numeric expanded candidates, including unmatched numeric tokens.
        # Flagged ranges are separate invalid expressions, not huge expansions.
        candidates=matched+sum(str(v).isdigit() for r in records for v in r['unmatched_tokens'])
        unmatched=sum(len(r['unmatched_tokens']) for r in records)
        rejected=0; large=0
        for r in records:
            marked=[v for v in r['unmatched_tokens'] if str(v).startswith(('rejected_range:','invalid_numeric_token:'))]
            rejected+=sum(str(v).startswith('rejected_range:') for v in marked)
            if len(r['matched_reference_indices'])>int(os.environ.get('TABULUS_MAX_CITATION_RANGE','500')):large+=1
            if marked:flags.append({'paper':p,'adapter':adapter,'table_id':t['table_id'],'row_index':r['row_index'],'value':r['value'],'flagged':json.dumps(marked,ensure_ascii=False)})
        rows.append({'paper':p,'adapter':adapter,'table_id':t['table_id'],'reference_column_rows':len(records),'citation_numbers':candidates,'linked_citations':matched,'total_links':total_links,'tokens_total':sum(r['tokens_total'] for r in records),'tokens_matched':sum(r['tokens_matched'] for r in records),'link_rate_pct':100*matched/candidates if candidates else 0,'unmatched_tokens':unmatched,'rejected_ranges':rejected,'large_explicit_lists':large})
    return rows,flags

def csv_out(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r));path.parent.mkdir(parents=True,exist_ok=True)
    with open(path,'w',encoding='utf-8',newline='') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def evaluate_gold(gold_root,out):
    from tabulus.reference_matching import match_selected_reference_tables
    reports=[]
    for paper in ('Miikkulainen_2013','Puurunen_2005'):
        g=gold_root/paper; bench=out/'controlled-step5'/paper;bench.mkdir(parents=True,exist_ok=True)
        gold5=read(g/'step5_reference_matching'/'gold.json');gold4=read(g/'step4_bibliography'/'gold.json')
        bib_entries=[{'index':int(r['nr']),'raw':r['ref'],'doi':'','source':'source-derived bibliography'} for r in gold4]
        bib=write(bench/'bibliography.json',{'entries':bib_entries,'printed_label_max':max(r['index'] for r in bib_entries)})
        tabs=[];expected={}
        for t in gold5['tables']:
            tid=t['table_id']; key=t['table_key']; orig=(g/'step5_reference_matching'/t['gold_csv']).resolve()
            with open(orig,encoding='utf-8-sig',newline='') as f:rows=list(csv.reader(f))
            pp=write(bench/(key+'.json'),{'table_id':tid,'tables':[{'rows':rows}]})
            tabs.append({'table_id':tid,'source_parsed':str(pp),'source_prediction':str(orig)})
            expected[tid]=t
        sel=write(bench/'selected_reference_tables.json',{'reconstruction_dir':str(bench),'tables':tabs});mp=bench/'reference_matches.json'
        match_selected_reference_tables(sel,bib,output_path=mp)
        counts=Counter()
        for t in read(mp)['matched_tables']:
            gold=expected[t['table_id']];counts['fragments']+=1
            counts['correct_reference_columns']+=t['reference_column_index']==gold['reference_column_index']
            exp={c['row_index']:set(c['bibliography_indices']) for c in gold['citation_cells']}
            pred={r['row_index']:set(r['matched_reference_indices']) for r in t['matches'] if not r.get('is_header') and r['matched_reference_indices']}
            for i in set(exp)|set(pred):
                e,a=exp.get(i,set()),pred.get(i,set());counts['tp']+=len(e&a);counts['fp']+=len(a-e);counts['fn']+=len(e-a);counts['gold_cells']+=i in exp;counts['exact_gold_cells']+=i in exp and a==e
        reports.append({'paper':paper,**counts,'f1_pct':100*2*counts['tp']/(2*counts['tp']+counts['fp']+counts['fn']) if counts['tp'] else 0})
    return reports

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--repo',type=Path,default=Path.home()/'tabulus');ap.add_argument('--runs',type=Path,default=Path.home()/'tabulus-runs');ap.add_argument('--out',type=Path,required=True);ap.add_argument('--gold',type=Path,default=Path.home()/'tabulus-gold');ap.add_argument('--grobid-url',default='http://localhost:8070');ap.add_argument('--max-range',type=int,default=500);ap.add_argument('--cache-only',action='store_true',help='No additional scholarly lookups; misses explicitly unresolved.');ap.add_argument('--installed-software',action='store_true',help='Use patched code in the actual Tabulus checkout.');ap.add_argument('--resume',action='store_true',help='Resume the same output directory/configuration.');ap.add_argument('--raw-cache-run',type=Path,help='Reuse fresh GROBID output from the previous unified run, including failed label recovery jobs.');ap.add_argument('--reuse-grobid',action='store_true',help='Reuse archived raw GROBID entries (same PDF label recovery), rather than make a new GROBID request.');args=ap.parse_args()
    args.out=args.out.resolve();args.repo=args.repo.resolve();args.runs=args.runs.resolve()
    if args.max_range<1:ap.error('max-range must be positive')
    if args.out==args.runs or (args.runs in args.out.parents and (args.runs/'.jvsta-finalize-work') not in args.out.parents) or args.out==args.repo or args.repo in args.out.parents:ap.error('--out must be separate from original paper directories')
    args.out.mkdir(parents=True,exist_ok=True);os.environ['TABULUS_MAX_CITATION_RANGE']=str(args.max_range)
    if not os.environ.get('TABULUS_CROSSREF_MAILTO') and os.environ.get('CROSSREF_MAILTO'):
        os.environ['TABULUS_CROSSREF_MAILTO']=os.environ['CROSSREF_MAILTO']
    if 'openrouter.ai' in os.environ.get('TABULUS_LLM_BASE_URL','') and not os.environ.get('TABULUS_LLM_API_KEY') and os.environ.get('OPENROUTER_API_KEY'):
        os.environ['TABULUS_LLM_API_KEY']=os.environ['OPENROUTER_API_KEY']
    config={'repo':str(args.repo),'runs':str(args.runs),'gold':str(args.gold.resolve()),'grobid_url':args.grobid_url,'max_range':args.max_range,'cache_only':args.cache_only,'reuse_grobid':args.reuse_grobid,'installed_software':args.installed_software,'raw_cache_run':str(args.raw_cache_run.resolve()) if args.raw_cache_run else None,'driver_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'label_code_sha256':hashlib.sha256((args.repo/'src'/'tabulus'/'bibliography'/'printed_labels.py' if args.installed_software else Path(__file__).with_name('printed_labels.py')).read_bytes()).hexdigest()}
    config_path=args.out/'configuration.json'
    if args.installed_software:
        src=args.repo/'src'
        if args.resume and read(config_path)!=config:raise RuntimeError('Resume configuration differs.')
        if not (src/'tabulus'/'bibliography'/'printed_labels.py').is_file():raise RuntimeError('Install printed-label module first.')
        if not args.resume:write(config_path,config)
    elif args.resume:
        if read(config_path)!=config:raise RuntimeError('Resume configuration differs; use a new output directory.')
        src=args.out/'software'/'src'
        if not (src/'tabulus'/'bibliography'/'printed_labels.py').is_file():raise RuntimeError('Cannot resume incomplete software installation.')
    else:
        src=install(args.repo,args.out/'software');write(config_path,config)
    sys.path.insert(0,str(src))
    from tabulus.bibliography.pipeline import extract_bibliography_artifact
    from tabulus.bibliography.printed_labels import write_labelled_bibliography
    from tabulus.reference_matching import match_selected_reference_tables
    from tabulus.resolved_export import export_resolved_csvs
    from tabulus.bibliography.models import BibliographyEntry
    from tabulus.reference_matching.matching import match_reference_value
    refs=tuple(BibliographyEntry(index=i,raw=f'Example {i}',doi='',source='test') for i in [3,999,1000,1001,1200,2390])
    if args.max_range>=2:assert match_reference_value('[1000-1001]',refs,max_reference_index=2390).matched_reference_indices==(1000,1001)
    r=match_reference_value('10871088–1097, 3',refs,max_reference_index=2390);assert r.matched_reference_indices==(3,) and any(x.startswith('rejected_range:') for x in r.unmatched_tokens)
    if args.max_range<1000:assert not match_reference_value('1–1000',refs,max_reference_index=2390).found
    dirs=[p for domain in ('ALD','ASD') for p in (args.runs/domain).iterdir() if p.is_dir() and (p/'step4').is_dir()]
    if len(dirs)!=10:raise RuntimeError(f'Expected exactly 10 JVSTA papers, got {len(dirs)}: {[p.name for p in dirs]}')
    status=[];allmetrics=[];allflags=[];completed=[]
    jobs=[]
    for p in sorted(dirs):
        o=args.out/'tabulus-runs'/p.parent.name/p.name; o.mkdir(parents=True,exist_ok=True)
        try:
            pdf=pdf_for(p);print('Step 4:',p.name,flush=True)
            if args.resume and all((o/'step4'/n).is_file() for n in ('bibliography.json','grobid_bibliography.json','label_alignment.json')):
                bib=o/'step4'/'bibliography.json'
            elif args.raw_cache_run or args.reuse_grobid:
                if args.raw_cache_run:
                    cached=args.raw_cache_run.resolve()/'tabulus-runs'/p.parent.name/p.name/'step4'
                    raw_file=one(cached.rglob('grobid_bibliography.json'),f'{p.name} fresh GROBID cache')
                    raw=read(raw_file)
                else:
                    raw=read(p/'step4'/'bibliography.json')
                class Cached:
                    def to_dict(self):return raw
                bib=write_labelled_bibliography(pdf,Cached(),o/'step4'/'bibliography.json')
            else:
                b=extract_bibliography_artifact(pdf,o/'step4',grobid_url=args.grobid_url)
                for name in ('bibliography.json','grobid_bibliography.json','label_alignment.json'):
                    shutil.move(str(Path(b).parent/name),str(o/'step4'/name))
                bib=o/'step4'/'bibliography.json'
            s=read(o/'step4'/'label_alignment.json')['summary'];status.append({'paper':p.name,'stage':'step4','status':'ok',**s}); print('  ',s['printed_label_count'],'labels;',s['aligned_entries'],'aligned',flush=True)
            matches=[]
            for a in ADAPTERS:
                ss=list((p/'step3'/a).rglob('selected_reference_tables.json'))
                if not ss:
                    status.append({'paper':p.name,'adapter':a,'stage':'step5','status':'no_step3_manifest'});continue
                sel=one(ss,f'{p.name}/{a} Step 3');outsel=relocate_selected(p,a,sel,o/'step5'/a/sel.parent.name/'selected_reference_tables.json');mp=outsel.with_name('reference_matches.json')
                match_selected_reference_tables(outsel,bib,output_path=mp);matches.append((a,mp)); mr,fr=metrics(p.name,a,mp);allmetrics+=mr;allflags+=fr
                status.append({'paper':p.name,'adapter':a,'stage':'step5','status':'ok','tables':len(mr)})
            if not matches:raise RuntimeError('No Step 5 artifacts')
            jobs.append((p,o,bib,matches))
        except Exception as e:
            status.append({'paper':p.name,'stage':'step4_or_5','status':'error','error':str(e)});print('ERROR',p.name,str(e),flush=True);(o/'error.log').write_text(traceback.format_exc())
    # All full-corpus Step 4/5 data first, even if a later service is unavailable.
    csv_out(args.out/'step5-per-fragment.csv',allmetrics);csv_out(args.out/'range-flags.csv',allflags);write(args.out/'run-status.json',status)
    for p,o,bib,matches in jobs:
        try:
            reg,stats=resolution_registry(p,o,bib,[mp for _,mp in matches],src,args.cache_only)
            status.append({'paper':p.name,'stage':'step6','status':'ok',**stats})
            for a,mp in matches:
                merge,index=continuation_index(p,a,mp)
                export_resolved_csvs(mp,reg,output_dir=o/'step7'/a,merge_continuations=merge,tables_index_path=index,reconstruction_root=(p/'step2'/a if not read(mp)['matched_tables'] else None))
                status.append({'paper':p.name,'adapter':a,'stage':'step7','status':'ok','exports':len(read(o/'step7'/a/'resolved_tables.json')['tables'])})
            completed.append(p.name)
        except Exception as e:
            status.append({'paper':p.name,'stage':'step6_or_7','status':'error','error':str(e)});print('ERROR',p.name,str(e),flush=True);(o/'error.log').write_text(traceback.format_exc())
        write(args.out/'run-status.json',status)
    # Gold evaluation is physically separated from all production processing.
    try:
        csv_out(args.out/'controlled-step5.csv',evaluate_gold(args.gold.resolve(),args.out))
    except Exception as e:
        status.append({'stage':'controlled-step5','status':'error','error':str(e)});print('Gold Step 5 evaluation error:',e,flush=True)
    # Tabulate manuscript-style median ranges.
    grouped=defaultdict(list)
    for r in allmetrics:grouped[(r['paper'],r['table_id'])].append(r)
    summary=[]
    for (paper,tid),rr in sorted(grouped.items()):
        d={'paper':paper,'table_id':tid,'adapters':len(rr)}
        for k in ('reference_column_rows','citation_numbers','linked_citations','link_rate_pct'):
            vals=[r[k] for r in rr];d.update({k+'_median':median(vals),k+'_min':min(vals),k+'_max':max(vals)})
        summary.append(d)
    csv_out(args.out/'step5-manuscript-summary.csv',summary)
    write(args.out/'run-status.json',status)
    write(args.out/'run-metadata.json',{'source_repo':str(args.repo),'source_commit':subprocess.run(['git','-C',str(args.repo),'rev-parse','HEAD'],capture_output=True,text=True).stdout.strip(),'range_max':args.max_range,'cache_only':args.cache_only,'fresh_grobid':not (args.reuse_grobid or args.raw_cache_run),'grobid_cache_run':str(args.raw_cache_run.resolve()) if args.raw_cache_run else None,'completed':completed,'expected_papers':[p.name for p in dirs],'gold_used_in_production':False,'software_files':{str(f.relative_to(src)):hashlib.sha256(f.read_bytes()).hexdigest() for f in src.rglob('*.py')}})
    # Small return archive: full corpus diagnostics + two gold-paper production
    # outputs for independent scoring against user's fixed gold annotations.
    result=args.out/'JVSTA-Unified-Results.zip'
    with zipfile.ZipFile(result,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for name in ('run-status.json','run-metadata.json','step5-per-fragment.csv','step5-manuscript-summary.csv','range-flags.csv','controlled-step5.csv'):
            if (args.out/name).is_file():z.write(args.out/name,name)
        for p in dirs:
            o=args.out/'tabulus-runs'/p.parent.name/p.name
            for f in o.rglob('*'):
                if not f.is_file():continue
                if f.name=='new-resolution.log':
                    tail='\n'.join(f.read_text(errors='replace').splitlines()[-35:]);
                    for key,value in os.environ.items():
                        if re.search(r'(?:KEY|TOKEN|PASSWORD|SECRET)',key,re.I) and len(value)>=5:tail=tail.replace(value,'[REDACTED]')
                    z.writestr(str(f.relative_to(args.out))+'.tail.txt',tail);continue
                if f.name=='error.log' or ('step4' in f.relative_to(o).parts and f.suffix=='.json') or (p.name in ('Miikkulainen_2013','Puurunen_2005') and ('step7' in f.relative_to(o).parts or 'step5' in f.relative_to(o).parts or f.name=='reference_resolution.json')):
                    z.write(f,f.relative_to(args.out))
    print(f'Completed {len(completed)}/10 papers. Return {result}',flush=True)
    if len(completed)!=10 or any(r.get('status')=='error' for r in status):sys.exit(1)
if __name__=='__main__':main()
