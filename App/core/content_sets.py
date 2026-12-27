"""Conservative photo cores, then assignment against frozen core members."""
from __future__ import annotations
from collections import Counter
import numpy as np
from .cluster import compute_medoid
from .models import PhotoSet
from .photo_content import content_distance
from .clothing import set_color_fields_from_photos

CORE_MINIMUM=3
CORE_THRESHOLD=.19
ATTACH_THRESHOLD=.25
ATTACH_MARGIN=.035
# Removing the folder's mean vector needs enough photos for the mean to be stable.
CENTER_MIN_PHOTOS=12
CENTER_FULL_PHOTOS=40
CENTER_WEIGHT=.5
CENTER_CORE_BONUS=.02
# Only a clearly dominant garment colour may forbid a pair.
COLOR_CONFLICT_CONFIDENCE=.85
CLOSE_COLORS=({'gray','beige','white'},{'blue','denim','gray'})

def centering_strength(count):
    """0 for small folders, 1 once the folder mean is reliable."""
    return float(np.clip((count-CENTER_MIN_PHOTOS)/(CENTER_FULL_PHOTOS-CENTER_MIN_PHOTOS),0.,1.))

def blend_centered(distance,photos):
    """Compare photos by what differs inside this folder, not by what all share.

    The result keeps the distribution of ``distance``, so thresholds stay valid
    and a folder with a single outfit does not become artificially spread out.
    """
    n=len(photos);strength=centering_strength(n)
    if strength<=0 or any(p.content_embedding is None for p in photos):return distance
    vectors=np.stack([np.asarray(p.content_embedding,dtype=np.float32) for p in photos])
    vectors/=np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1e-8)
    vectors=vectors-vectors.mean(axis=0)
    norms=np.linalg.norm(vectors,axis=1,keepdims=True)
    if not np.isfinite(vectors).all() or float(norms.min())<1e-4:return distance
    vectors/=norms
    upper=np.triu_indices(n,1)
    base=distance[upper].astype(np.float64);centered=1.-(vectors@vectors.T)[upper].astype(np.float64)
    if base.std()<1e-6 or centered.std()<1e-6:return distance
    weight=CENTER_WEIGHT*strength
    mixed=(1-weight)*(base-base.mean())/base.std()+weight*(centered-centered.mean())/centered.std()
    matched=np.empty_like(base);matched[np.argsort(mixed,kind='stable')]=np.sort(base)
    result=np.zeros_like(distance);result[upper]=matched
    return result+result.T

def outfit_distances(photos):
    n=len(photos)
    # Bans go after centering: re-ranking would otherwise partly undo them.
    base=content_distance(np.zeros((n,n),dtype=np.float32),photos,conflicts=False)
    numerator=.5*base;denominator=np.full_like(base,.5)
    for part,field in enumerate(('upper_embedding','lower_embedding')):
        dim=next((np.asarray(getattr(p,field)).size for p in photos if getattr(p,field) is not None),0)
        if not dim:continue
        vectors=np.zeros((n,dim),dtype=np.float32);valid=np.zeros(n,dtype=bool)
        hist=np.zeros((n,18),dtype=np.float32)
        for i,p in enumerate(photos):
            v=getattr(p,field)
            if len(p.garment_confidences)==2 and p.garment_confidences[part]>=.55 and v is not None:
                norm=np.linalg.norm(v)
                if norm>0 and np.isfinite(v).all():vectors[i]=v/norm;valid[i]=True
                if p.garment_histograms is not None:hist[i]=np.sqrt(p.garment_histograms[part])
        known=valid[:,None]&valid[None,:]
        d=.8*np.clip(1-vectors@vectors.T,0,2)+.2*np.clip(1-hist@hist.T,0,1)
        texture_dim=next((p.garment_textures.shape[1] for p in photos if p.garment_textures is not None),0)
        if texture_dim:
            texture=np.zeros((n,texture_dim),dtype=np.float32);textured=np.zeros(n,dtype=bool)
            for i,p in enumerate(photos):
                if p.garment_textures is not None and valid[i]:
                    v=p.garment_textures[part];norm=np.linalg.norm(v)
                    if norm>0:texture[i]=v/norm;textured[i]=True
            available=textured[:,None]&textured[None,:]
            texture_distance=np.clip(1-texture@texture.T,0,2)
            comparable=available&(d>.01)&(d<.30)&(texture_distance>.01)
            # The two encoders have different cosine scales; align without labels.
            scale=1.
            if int(comparable.sum())>=10:
                scale=float(np.clip(np.median(d[comparable])/np.median(texture_distance[comparable]),.25,2.))
            d=np.where(available,.65*d+.35*texture_distance*scale,d)
        numerator+=.25*d*known;denominator+=.25*known
    distance=blend_centered(numerator/denominator,photos)
    for i,a in enumerate(photos):
        for j in range(i):
            b=photos[j]
            conflict=a.people_count>0 and b.people_count>0 and a.people_count!=b.people_count
            if a.style not in ('','unknown') and b.style not in ('','unknown'):
                conflict |= a.style!=b.style
            if a.manual_labels and b.manual_labels:
                conflict |= a.action!=b.action or a.nsfw!=b.nsfw
            for field in ('clothing_upper','clothing_lower'):
                av,bv=getattr(a,field),getattr(b,field)
                ac,bc=getattr(a,field+'_confidence') or a.clothing_confidence,getattr(b,field+'_confidence') or b.clothing_confidence
                if (min(ac,bc)>=COLOR_CONFLICT_CONFIDENCE and av and bv and av!=bv
                        and 'multicolor' not in (av,bv) and not any({av,bv}<=close for close in CLOSE_COLORS)):
                    conflict=True
            if conflict:distance[i,j]=distance[j,i]=max(.45,distance[i,j])
    np.fill_diagonal(distance,0.)
    return distance

def two_stage_sets(photos,indices,requested_minimum=6,should_cancel=None):
    selected=[photos[i] for i in indices]
    if not selected:return [],[]
    distances=outfit_distances(selected)
    if should_cancel and should_cancel():raise InterruptedError('cancelled')
    seed_distances=distances.copy()
    core_threshold=CORE_THRESHOLD+CENTER_CORE_BONUS*centering_strength(len(selected))
    if requested_minimum>=CORE_MINIMUM:
        neighbours=distances<=core_threshold
        np.fill_diagonal(neighbours,False)
        common=neighbours.astype(np.int32)@neighbours.astype(np.int32).T
        unsupported=neighbours&(common==0)
        seed_distances[unsupported]=.45
    from scipy.cluster.hierarchy import linkage,fcluster
    from scipy.spatial.distance import squareform
    if len(selected)==1:
        raw=[[0]]
    else:
        labels=fcluster(linkage(squareform(seed_distances,checks=False),method='complete'),
                        t=core_threshold,criterion='distance')
        raw=[np.flatnonzero(labels==label).tolist() for label in sorted(set(labels))]
    # A seed requires multiple consistent members, rather than one favourable edge.
    cores=[g for g in raw if len(g)>=max(2,min(CORE_MINIMUM,requested_minimum)) and float(np.quantile(distances[np.ix_(g,g)],.9))<=.30]
    assigned={i for g in cores for i in g};groups=[list(g) for g in cores]
    for i,p in enumerate(selected):
        if i in assigned:continue
        if should_cancel and should_cancel():raise InterruptedError('cancelled')
        scores=[]
        for k,core in enumerate(cores):
            d=np.sort(distances[i,core]);support=int((d<=ATTACH_THRESHOLD).sum())
            score=float(d[:min(3,len(d))].mean())
            # Never attach a known conflict just because two other examples look similar.
            if support>=2 and float(d.max())<=.30:scores.append((score,k,support))
        scores.sort()
        if not scores:continue
        score,k,support=scores[0];gap=scores[1][0]-score if len(scores)>1 else 1.
        if score<=ATTACH_THRESHOLD and gap>=ATTACH_MARGIN:
            if float(distances[i,groups[k]].max())>=.44:
                continue
            groups[k].append(i);assigned.add(i)
            p.assignment_confidence=float(max(0.,1-score/ATTACH_THRESHOLD)*min(1.,gap/ATTACH_MARGIN))
            p.assignment_reason=f'Согласны {support} опорных фото; расстояние {score:.3f}; отрыв {gap:.3f}'
    result=[]
    from .action import get_action_catalog
    catalog=get_action_catalog()
    for core,group in zip(cores,groups):
        members=[indices[i] for i in group]
        features=np.stack([selected[i].content_embedding for i in group])
        center=compute_medoid(list(range(len(group))),features)
        representative=photos[members[center]]
        votes=Counter(photos[i].action for i in members if photos[i].action!='unknown')
        action=votes.most_common(1)[0][0] if votes else 'unknown'
        item=PhotoSet(members=sorted(members),medoid=members[center],style=representative.style,
                      style_label=representative.style_label,theme=representative.theme,
                      theme_label=representative.theme_label,action=action,action_label=catalog.label(action),
                      nsfw=any(photos[i].nsfw for i in members),nsfw_score=max(photos[i].nsfw_score for i in members),
                      review_required=len(members)<requested_minimum)
        for i in core:
            selected[i].assignment_reason='Опорная группа из нескольких согласованных фото'
            selected[i].assignment_confidence=1.
        set_color_fields_from_photos(item,photos);result.append(item)
    return sorted(result,key=lambda g:-g.size),[indices[i] for i in range(len(selected)) if i not in assigned]
