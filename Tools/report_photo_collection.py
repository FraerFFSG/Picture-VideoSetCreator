"""Compare frozen collection runs against local visual outfit annotations."""
from __future__ import annotations
import argparse,html,json
from pathlib import Path
from collections import Counter
from PIL import Image,ImageOps

def metrics(data,reference,common):
    true=false=0;groups_mixed=0
    for group in data['sets']:
        labels=[reference[n] for n in group if n in reference and n in common]
        groups_mixed+=len(set(labels))>1
        for i,a in enumerate(labels):
            for b in labels[i+1:]:
                if a==b:true+=1
                else:false+=1
    counts=Counter(reference[n] for n in common if n in reference)
    positive=sum(n*(n-1)//2 for n in counts.values())
    return {'photos':data['count'],'sets':len(data['sets']),
            'grouped':data['count']-len(data['leftovers']),'leftovers':len(data['leftovers']),
            'correct_grouped_pairs':true,'incorrect_grouped_pairs':false,
            'pair_precision':round(true/max(1,true+false),4),
            'pair_recall':round(true/max(1,positive),4),
            'mixed_groups_in_reference':groups_mixed}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('report',type=Path);args=parser.parse_args();root=args.report
    before=json.loads((root/'before.json').read_text(encoding='utf-8'))
    after=json.loads((root/'after.json').read_text(encoding='utf-8'))
    annotations=json.loads((root/'reference.json').read_text(encoding='utf-8'));reference=annotations['labels']
    common={p['name'] for p in before['photos']} & {p['name'] for p in after['photos']}
    summary={'before':metrics(before,reference,common),'after':metrics(after,reference,common),
             'reviewed_images':len(reference)+len(annotations['ambiguous']),
             'labelled_images':len(reference),'ambiguous_excluded':len(annotations['ambiguous']),
             'common_images_for_pair_comparison':len(common),
             'labelled_common_images_for_pair_comparison':len(common & set(reference)),
             'reference_criterion':annotations['criterion'],
             'limitation':'Visual outfit-family reference on this collection; exploratory validation, not an independent benchmark. Pair precision measures compatible outfits within sets; recall includes fragmentation and leftovers. It does not establish action or pose recognition accuracy.'}
    (root/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    thumbnails=root/'thumbs';thumbnails.mkdir(exist_ok=True);folder=Path(after['folder'])
    for i,photo in enumerate(after['photos']):
        target=thumbnails/f'{i}.jpg'
        if not target.exists():
            with Image.open(folder/photo['name']) as im:
                im.draft('RGB',(320,320));im=ImageOps.exif_transpose(im).convert('RGB');im.thumbnail((160,180));im.save(target,quality=85)
    byname={p['name']:(i,p) for i,p in enumerate(after['photos'])}
    pieces=['<!doctype html><html lang="ru"><meta charset="utf-8"><title>Проверка фотоколлекции</title>',
            '<style>body{background:#17191e;color:#eee;font:15px sans-serif;margin:24px}section{border:1px solid #555;padding:12px;margin:16px 0}.photos{display:flex;flex-wrap:wrap;gap:8px}figure{margin:0;width:165px}img{max-width:160px;height:180px;object-fit:contain}figcaption{font-size:11px;overflow-wrap:anywhere}table{border-collapse:collapse}td,th{padding:8px;border:1px solid #555}.mixed{border-color:#e9a24e}</style>',
            '<h1>Проверка всего сборника</h1><p>Все 379 фото просмотрены. Для метрик размечены семейства видимых комплектов одежды; 19 неоднозначных кадров исключены. Метрики не оценивают точность действий и поз.</p>',
            '<table><tr><th>Прогон</th><th>Фото</th><th>Сетов</th><th>В сетах</th><th>Вне сетов</th><th>Точность пар</th><th>Полнота пар</th></tr>']
    for label,key in [('До','before'),('После','after')]:
        m=summary[key];pieces.append(f'<tr><td>{label}</td><td>{m["photos"]}</td><td>{m["sets"]}</td><td>{m["grouped"]}</td><td>{m["leftovers"]}</td><td>{m["pair_precision"]:.1%}</td><td>{m["pair_recall"]:.1%}</td></tr>')
    pieces+=['</table><p>Оранжевая рамка — в группе несколько комплектов по визуальной разметке. Проверка выполнена на этом же сборнике, это не независимая оценка качества.</p>']
    for group_id,group in enumerate(after['sets']+[after['leftovers']]):
        labels=Counter(reference[n] for n in group if n in reference)
        title=f'Сет {group_id+1}' if group_id<len(after['sets']) else 'Вне сетов'
        pieces.append(f'<section class="{"mixed" if len(labels)>1 else ""}"><h2>{title} · {len(group)} фото</h2><p>Комплекты разметки: {html.escape(str(dict(labels)))}</p><div class="photos">')
        for name in group:
            i,p=byname[name];description=f'{name} · {p["clothing_upper"] or "?"}/{p["clothing_lower"] or "?"} · {p["action"]} · разметка {reference.get(name,"неоднозначно")}'
            pieces.append(f'<figure><a href="{html.escape((folder/name).as_uri())}"><img loading="lazy" src="thumbs/{i}.jpg"></a><figcaption>{html.escape(description)}</figcaption></figure>')
        pieces.append('</div></section>')
    pieces.append('</html>');(root/'review.html').write_text('\n'.join(pieces),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
