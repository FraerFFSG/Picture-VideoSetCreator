"""Person-centred photo features, independent of scene embeddings."""
from __future__ import annotations
import numpy as np
from .config import CACHE_DIR, local_model_dir
from .embed import load_rgb
from .sqlite_cache import SqliteJsonStore

VERSION = 'photo-content-v7'

def subject_regions(image, boxes):
    w,h=image.size
    if boxes:
        x0=min(b[0] for b in boxes); y0=min(b[1] for b in boxes)
        x1=max(b[2] for b in boxes); y1=max(b[3] for b in boxes)
        dx=(x1-x0)*.04;dy=(y1-y0)*.03
        rect=(max(0,int((x0-dx)*w)),max(0,int((y0-dy)*h)),
              min(w,int((x1+dx)*w)),min(h,int((y1+dy)*h)))
        subject=image.crop(rect)
    else:
        subject=image.copy()
    sw,sh=subject.size
    upper=subject.crop((int(sw*.16),int(sh*.20),max(int(sw*.84),int(sw*.16)+1),max(int(sh*.60),int(sh*.20)+1)))
    lower=subject.crop((int(sw*.16),int(sh*.57),max(int(sw*.84),int(sw*.16)+1),max(int(sh*.93),int(sh*.57)+1)))
    return subject,upper,lower

def patterned(image):
    hsv=np.asarray(image.resize((64,64)).convert('HSV'),dtype=np.float32)
    hue=hsv[:,:,0]/255*360;sat=hsv[:,:,1]/255;val=hsv[:,:,2]/255
    valid=(sat>.45)&(val>.18)&~((hue>10)&(hue<48)&(sat<.6))
    bins=((hue+15)//60).astype(int)%6
    fractions=np.bincount(bins[valid],minlength=6)/4096.
    return bool((fractions>.08).sum()>=2 and fractions.sum()>.25)

class PhotoContent:
    def __init__(self, embedder, detector, dino=None):
        self.embedder,self.detector=embedder,detector
        self.dino=dino if local_model_dir("dinov2-base") else None
        from .garments import GarmentParser
        self.garments=GarmentParser(getattr(embedder,'device_pref','auto'))
        self.store=SqliteJsonStore(CACHE_DIR/'photo_content_v1.db')

    def ensure(self, photos, should_cancel=None):
        signature=VERSION+'|'+str(self.embedder.cache_tag)+'|'+self.garments.signature+('|dino-texture' if self.dino is not None else '')
        todo=[]
        for p in photos:
            if p.is_video: continue
            data=self.store.get(p.cache_key)
            if data and data.get('signature')==signature:
                try:
                    vectors=np.asarray(data['vectors'])
                    if vectors.shape!=(3,int(self.embedder.dim)) or not np.isfinite(vectors).all():
                        raise ValueError('invalid content vectors')
                    self.apply(p,data)
                    continue
                except (KeyError,ValueError,TypeError):
                    pass
            todo.append(p)
        for start in range(0,len(todo),6):
            if should_cancel and should_cancel():raise InterruptedError('cancelled')
            chunk=[];images=[]
            for p in todo[start:start+6]:
                try:images.append(load_rgb(p.path,960));chunk.append(p)
                except OSError:continue
            boxes=self.detector.detect_people(images) if images else []
            parsed=self.garments.parse(images,boxes,should_cancel) if images and self.garments.available else None
            views=[];patterns=[];garment_data=[]
            for idx,(im,b) in enumerate(zip(images,boxes)):
                regions=subject_regions(im,b)
                if parsed is not None:
                    upper,lower=parsed[idx]
                    regions=(regions[0],upper[0],lower[0])
                    garment_data.append({'confidence':[upper[1],lower[1]],'histograms':[upper[2].tolist(),lower[2].tolist()],'colors':[upper[4],lower[4]]})
                    patterns.append([upper[3],lower[3],False])
                else:
                    garment_data.append({})
                    patterns.append([patterned(regions[1]),patterned(regions[2]),patterned(regions[0])])
                views.extend(regions)
            if not views:continue
            vectors=self.embedder.embed_images(views,should_cancel=should_cancel)
            textures=None
            if self.dino is not None and parsed is not None:
                texture_views=[view for i,view in enumerate(views) if i%3!=0]
                textures=self.dino.embed_images(texture_views,should_cancel=should_cancel)
            for i,(p,b) in enumerate(zip(chunk,boxes)):
                data={'signature':signature,'boxes':b,'vectors':vectors[i*3:i*3+3].tolist(),'patterns':patterns[i],'garments':garment_data[i],'garment_signature':self.garments.signature}
                if textures is not None:data['textures']=textures[i*2:i*2+2].tolist()
                self.store.put(p.cache_key,data);self.apply(p,data)
            self.store.save()

    @staticmethod
    def apply(photo,data):
        vectors=np.asarray(data['vectors'],dtype=np.float32)
        photo.content_embedding,photo.upper_embedding,photo.lower_embedding=vectors
        photo.person_boxes=data['boxes']
        photo.patterned_regions=data.get('patterns',[False,False])
        photo.garment_signature=data.get('garment_signature','')
        photo.garment_textures=np.asarray(data['textures'],dtype=np.float32) if 'textures' in data else None
        garment=data.get('garments',{})
        photo.garment_confidences=garment.get('confidence',[])
        photo.garment_colors=garment.get('colors',[])
        photo.garment_histograms=np.asarray(garment['histograms'],dtype=np.float32) if 'histograms' in garment else None

def content_distance(dist, photos, start=0, conflicts=True):
    """Photo distances: subject first; actions, clothing and people refine it.

    ``conflicts=False`` leaves colour bans to the caller.
    """
    n=len(photos);dim=next((np.asarray(p.content_embedding).size for p in photos
                            if p.content_embedding is not None),0)
    if not dim:return dist
    features=np.zeros((n,dim),dtype=np.float32);valid=np.zeros(n,dtype=bool)
    for i,p in enumerate(photos):
        v=p.content_embedding
        if not p.is_video and v is not None and np.asarray(v).size==dim:
            norm=np.linalg.norm(v)
            if np.isfinite(v).all() and norm>0:features[i]=v/norm;valid[i]=True
    stop=start+len(dist);known=valid[start:stop,None]&valid[None,:]
    numerator=.85*np.clip(1-features[start:stop]@features.T,0,2)
    denominator=np.full_like(numerator,.85)
    for field,weight in (('action',.08),('clothing_upper',.08),('clothing_lower',.08),('pose',.04),('people_count',.12)):
        values=np.asarray([str(min(p.people_count,4)) if field=='people_count' and p.people_count>=0 else str(getattr(p,field,'')) for p in photos])
        usable=~np.isin(values,['','unknown','none','-1'])
        mask=usable[start:stop,None]&usable[None,:]
        confidence=np.asarray([p.action_confidence if field=='action' else getattr(p,field+'_confidence',0.) or p.clothing_confidence if field.startswith('clothing') else 1. for p in photos],dtype=np.float32)
        weights=weight*np.minimum(confidence[start:stop,None],confidence[None,:])*mask
        numerator+=weights*(values[start:stop,None]!=values[None,:]);denominator+=weights
    distance=numerator/denominator
    for field in ('clothing_upper','clothing_lower') if conflicts else ():
        values=np.asarray([str(getattr(p,field,'')) for p in photos])
        reliable=np.asarray([(getattr(p,field+'_confidence',0.) or p.clothing_confidence)>=.55 for p in photos]) & ~np.isin(values,['','unknown','multicolor'])
        conflict=(values[start:stop,None]!=values[None,:])&reliable[start:stop,None]&reliable[None,:]
        # Adjacent pale colours are sensitive to illumination, not hard boundaries.
        pale=np.isin(values,['white','gray','beige','yellow'])
        conflict &= ~(pale[start:stop,None]&pale[None,:])
        distance=np.where(conflict,np.maximum(distance,.40),distance)
    return np.where(known,distance,dist).astype(np.float32)
