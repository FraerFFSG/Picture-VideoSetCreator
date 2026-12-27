"""Isolated full-collection replay and an HTML review gallery. Never moves media."""
from __future__ import annotations
import argparse,ast,hashlib,json,os,shutil,sqlite3,sys,time
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE/'App'))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--output',type=Path,default=BASE/'Reports/photo-quality')
    parser.add_argument('--baseline',action='store_true')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    import core.config as config
    original=config.CACHE_DIR
    isolated=args.output/'cache';isolated.mkdir(exist_ok=True)
    if not args.baseline:
        for src in original.glob('*.npz'):
            if not (isolated/src.name).exists():shutil.copy2(src,isolated/src.name)
        for name in ('themes_v1.db','photo_content_v1.db'):
            target=isolated/name
            if not target.exists():
                with sqlite3.connect('file:'+(original/name).resolve().as_posix()+'?mode=ro',uri=True) as source,sqlite3.connect(target) as dest:
                    source.backup(dest)
        config.CACHE_DIR=isolated
    from dataclasses import replace
    import numpy as np
    from core.scan import scan_folder
    from core.embed import ClipEmbedder
    from core.photo_content import PhotoContent
    import core.theme as theme
    from core.pipeline import ModelHub,Reporter,_cluster_with_names
    settings=replace(config.load_settings(),vlm_enabled=False,use_name_sets=False,find_duplicates_first=False)
    photos,errors=scan_folder(args.folder,False)
    if args.baseline:
        embedder=ClipEmbedder();tag=f'{embedder.cache_tag}_dino_v2'
        digest=hashlib.md5(f'{args.folder.resolve()}|{tag}'.encode()).hexdigest()[:12]
        meta=json.loads((original/f'emb_{digest}.json').read_text())
        vectors=np.fromfile(original/f'emb_{digest}.bin',dtype=np.float32).reshape(-1,meta['dim'])
        db=sqlite3.connect('file:'+(original/'themes_v1.db').resolve().as_posix()+'?mode=ro',uri=True)
        content=sqlite3.connect('file:'+(original/'photo_content_v1.db').resolve().as_posix()+'?mode=ro',uri=True)
        active=[];entries={}
        for p in photos:
            a=db.execute('select value from kv where key=?',(p.cache_key,)).fetchone()
            b=content.execute('select value from kv where key=?',(p.cache_key,)).fetchone()
            index=meta['keys'].get(p.cache_key)
            if a is None or b is None or index is None:continue
            entries[p.cache_key]=json.loads(a[0]);PhotoContent.apply(p,json.loads(b[0]))
            p.semantic_dim=embedder.dim;p.clip_embedding=vectors[index,:embedder.dim]
            p.clip_embedding=p.clip_embedding/max(np.linalg.norm(p.clip_embedding),1e-8);active.append(p)
        class Cache:
            def get(self,p):return entries[p.cache_key]
        analyzer=object.__new__(theme.ThemeAnalyzer);analyzer.cache=Cache();analyzer.settings=settings;analyzer._apply_cache(active)
        photos=active;emb=np.stack([vectors[meta['keys'][p.cache_key]] for p in photos])
        source=Path(theme.__file__).read_text(encoding='utf-8')
        fn=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='refine_sets')
        code='\n'.join(source.splitlines()[fn.lineno-1:fn.end_lineno])
        start=code.index('    available = sorted(');end=code.index('    catalog = get_action_catalog()',start)
        code=code[:start]+code[end:];scope=dict(vars(theme));exec(compile(code,'baseline-refinement','exec'),scope)
        refine=scope['refine_sets']
        # Reproduce the previous scalar confidence gate as well as its refinement.
        import inspect
        import core.photo_content as photo_content
        distance_source=inspect.getsource(photo_content.content_distance).replace(
            "(getattr(p,field+'_confidence',0.) or p.clothing_confidence)>=.55",
            "p.clothing_confidence>=.35")
        distance_scope=dict(vars(photo_content));exec(compile(distance_source,'baseline-distance','exec'),distance_scope)
        photo_content.content_distance=distance_scope['content_distance']
    else:
        hub=ModelHub();hub.configure(settings)
        report=Reporter(lambda t:print(t,flush=True),lambda _:None,lambda:False)
        started=time.monotonic();emb=hub.embed(photos,args.folder,report,settings)
        hub.analyze_themes(photos,report);print('Recognition seconds',round(time.monotonic()-started,2),flush=True)
        refine=theme.refine_sets
    _,_,members,medoids,left=_cluster_with_names(photos,emb,settings)
    groups,left=refine(members,medoids,left,photos,emb,settings.min_set_size,True,settings.min_video_set_size,settings.split_by_clothing_color)
    fields=('people_count','action','action_confidence','pose','nsfw_score','clothing_upper','clothing_lower','clothing_upper_confidence','clothing_lower_confidence','assignment_reason','assignment_confidence')
    payload={'folder':str(args.folder),'count':len(photos),'errors':errors,
             'sets':[[photos[i].path.name for i in g.members] for g in groups],
             'leftovers':[photos[i].path.name for i in left],
             'photos':[{'name':p.path.name,**{f:getattr(p,f) for f in fields}} for p in photos]}
    name='before' if args.baseline else 'after'
    (args.output/(name+'.json')).write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'phase':name,'photos':len(photos),'sets':len(groups),'in_sets':sum(g.size for g in groups),'leftovers':len(left)}),flush=True)
    if not args.baseline:
        from main import _hard_exit
        _hard_exit(0)
    return 0

if __name__=='__main__':raise SystemExit(main())
