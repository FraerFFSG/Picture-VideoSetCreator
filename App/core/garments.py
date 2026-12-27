"""Local clothing parsing. No downloads or remote image requests at runtime."""
from __future__ import annotations
import numpy as np
from PIL import Image
from .config import local_model_dir

MODEL_NAME = 'segformer-b2-clothes'
MODEL_REVISION = '584abc1e1d260e23c0fc627c5217a09b2b461046'
UPPER_CLASSES = (4,7)
LOWER_CLASSES = (5,6,7)

def person_crop(image, boxes):
    """Crop around detected people: garments get more of the parser's input."""
    if not boxes:return image
    w,h=image.size
    x0=min(b[0] for b in boxes);y0=min(b[1] for b in boxes)
    x1=max(b[2] for b in boxes);y1=max(b[3] for b in boxes)
    dx=(x1-x0)*.06;dy=(y1-y0)*.06
    rect=(max(0,int((x0-dx)*w)),max(0,int((y0-dy)*h)),min(w,int((x1+dx)*w)+1),min(h,int((y1+dy)*h)+1))
    return image.crop(rect) if rect[2]-rect[0]>=32 and rect[3]-rect[1]>=32 else image

def masked_region(image, labels, probabilities, classes):
    labels=np.asarray(labels); probabilities=np.asarray(probabilities)
    mask=np.isin(labels,classes)&(probabilities>=.55)
    if mask.sum()<max(16,mask.size*.003):
        return Image.new('RGB',(64,64),(127,127,127)),0.,np.zeros(18,dtype=np.float32),False
    rgb=np.asarray(image.resize((labels.shape[1],labels.shape[0])))
    pixels=rgb[mask]
    hsv=np.asarray(Image.fromarray(rgb).convert('HSV'),dtype=np.float32)[mask]/255.
    hue,saturation,value=hsv.T
    bins=np.where(saturation<.15, np.where(value<.2,15,np.where(value>.78,17,16)),np.minimum(14,(hue*15).astype(int)))
    hist=np.bincount(bins.astype(int),minlength=18).astype(np.float32);hist/=hist.sum()
    patterned=bool((hist[:15]>.1).sum()>=3)
    canvas=np.full_like(rgb,127);canvas[mask]=pixels
    yy,xx=np.nonzero(mask)
    region=Image.fromarray(canvas).crop((max(0,int(xx.min())-3),max(0,int(yy.min())-3),min(rgb.shape[1],int(xx.max())+4),min(rgb.shape[0],int(yy.max())+4)))
    return region,float(probabilities[mask].mean()),hist,patterned

PIXEL_COLORS=('black','white','gray','beige','brown','red','pink','orange','yellow','green','blue','purple')

def rgb_to_lab(rgb):
    x=np.asarray(rgb,dtype=np.float32)/255.
    x=np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
    xyz=x@np.array([[.4124564,.2126729,.0193339],[.3575761,.7151522,.1191920],[.1804375,.0721750,.9503041]],dtype=np.float32)
    xyz=xyz/np.array([.95047,1.,1.08883],dtype=np.float32)
    f=np.where(xyz>.008856,np.cbrt(xyz),7.787*xyz+16/116)
    return np.stack([116*f[...,1]-16,500*(f[...,0]-f[...,1]),200*(f[...,1]-f[...,2])],axis=-1)

def name_pixels(rgb):
    """Index of PIXEL_COLORS for every pixel, by lightness, chroma and hue in Lab."""
    light,a,b=np.moveaxis(rgb_to_lab(rgb),-1,0)
    chroma=np.hypot(a,b);hue=np.degrees(np.arctan2(b,a))%360
    neutral=chroma<np.where(light<30,7,9);vivid=~neutral
    reddish=vivid&((hue>=345)|(hue<40));warm=vivid&(hue>=40)&(hue<108)
    rules=((neutral&(light<28),'black'),(neutral&(light>=80),'white'),(neutral,'gray'),
           (vivid&(light<18),'black'),(reddish&(light<32)&(chroma<25),'brown'),
           (warm&(light<48)&(chroma<45),'brown'),(warm&(light>=48)&(chroma<30),'beige'),
           (reddish&((hue>=345)|(hue<25))&(light>58),'pink'),
           (vivid&(hue>=25)&(hue<45)&(light>62)&(chroma<45),'pink'),(reddish,'red'),
           (vivid&(hue<68),'orange'),(vivid&(hue<108),'yellow'),(vivid&(hue<195),'green'),
           (vivid&((hue<293)|((hue<307)&(chroma>=45))),'blue'),(vivid&(hue<325),'purple'))
    return np.select([rule for rule,_ in rules],[PIXEL_COLORS.index(code) for _,code in rules],PIXEL_COLORS.index('pink'))

def garment_colors(image, labels, probabilities, classes):
    """Shares of named colours over garment pixels, largest first."""
    mask=np.isin(labels,classes)&(np.asarray(probabilities)>=.55)
    if mask.sum()<max(16,mask.size*.003):return {}
    rgb=np.asarray(image.resize((mask.shape[1],mask.shape[0])))[mask]
    shares=np.bincount(name_pixels(rgb).astype(int),minlength=len(PIXEL_COLORS))/len(rgb)
    return {PIXEL_COLORS[i]:round(float(shares[i]),4) for i in np.argsort(-shares,kind='stable') if shares[i]>=.02}

class GarmentParser:
    def __init__(self,device_pref='auto'):
        self.device_pref=device_pref;self.model=None;self.processor=None;self.device=None

    @property
    def available(self):return local_model_dir(MODEL_NAME) is not None

    @property
    def signature(self):return 'garments-v2|'+MODEL_REVISION if self.available else 'garments-unavailable'

    def load(self):
        if self.model is not None:return
        import torch
        from transformers import AutoImageProcessor,SegformerForSemanticSegmentation
        path=local_model_dir(MODEL_NAME)
        if path is None:raise FileNotFoundError('Local clothing segmentation model is missing')
        self.device=torch.device('cuda' if self.device_pref!='cpu' and torch.cuda.is_available() else 'cpu')
        self.processor=AutoImageProcessor.from_pretrained(path,local_files_only=True)
        self.model=SegformerForSemanticSegmentation.from_pretrained(path,local_files_only=True).to(self.device).eval()

    def parse(self,images,boxes=None,should_cancel=None):
        import torch
        self.load();result=[]
        crops=[person_crop(im,b) for im,b in zip(images,boxes or [[] for _ in images])]
        for start in range(0,len(crops),2):
            if should_cancel and should_cancel():raise InterruptedError('cancelled')
            batch=crops[start:start+2]
            inputs=self.processor(images=batch,return_tensors='pt')
            inputs={k:v.to(self.device) for k,v in inputs.items()}
            with torch.inference_mode():logits=self.model(**inputs).logits.float()
            probs=logits.softmax(dim=1)
            confidence,labels=probs.max(dim=1)
            for im,lab,conf in zip(batch,labels.cpu().numpy(),confidence.cpu().numpy()):
                result.append(tuple(masked_region(im,lab,conf,classes)+(garment_colors(im,lab,conf,classes),)
                                    for classes in (UPPER_CLASSES,LOWER_CLASSES)))
        return result
