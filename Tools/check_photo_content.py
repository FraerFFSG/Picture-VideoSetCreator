"""Replay photo recognition without moving files, using isolated caches."""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / 'App'))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('folders', nargs='+', type=Path)
    args=parser.parse_args()
    import core.config as config
    config.CACHE_DIR=BASE/'temp'/'photo-content-cache'
    config.CACHE_DIR.mkdir(parents=True,exist_ok=True)
    from core.pipeline import ModelHub, Reporter, _cluster_with_names
    from core.scan import scan_folder
    from core.theme import refine_sets
    from dataclasses import replace
    settings=replace(config.load_settings(), vlm_enabled=False, use_name_sets=False,
                     find_duplicates_first=False)
    hub=ModelHub(); hub.configure(settings)
    report=Reporter(lambda s: print(s,flush=True),lambda _:None,lambda:False)
    results=[]
    for folder in args.folders:
        photos,errors=scan_folder(folder,False)
        emb=hub.embed(photos,folder,report,settings)
        hub.analyze_themes(photos,report)
        _,_,members,medoids,left=_cluster_with_names(photos,emb,settings)
        sets,left=refine_sets(members,medoids,left,photos,emb,settings.min_set_size,True,
                            settings.min_video_set_size,settings.split_by_clothing_color)
        fields=('people_count','theme','pose','action','action_confidence','clothing_upper',
                'clothing_lower','clothing_confidence','nsfw_score')
        results.append({'folder':str(folder),'photos':[{'name':p.path.name,**{f:getattr(p,f) for f in fields}} for p in photos],
                        'sets':[[photos[i].path.name for i in s.members] for s in sets],
                        'leftovers':[photos[i].path.name for i in left],'errors':errors})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Saved',args.output,flush=True)
    from main import _hard_exit
    _hard_exit(0)

if __name__=='__main__':
    code=main();sys.stdout.flush();sys.stderr.flush();os._exit(code)
