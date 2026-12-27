from __future__ import annotations
import sys, unittest, contextlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'App'))
import numpy as np
from PIL import Image
from core.models import Photo
from core.photo_content import subject_regions, patterned, content_distance
from core.action import ActionClassifier
from core.embed import ClipEmbedder
from core.distances import condensed_distances
from core.cluster import weighted_distance_matrix

class PhotoContentTests(unittest.TestCase):
    def photo(self, name, vector):
        return Photo(Path(name),name,0.,0,content_embedding=np.array(vector,dtype=np.float32),people_count=1)

    def test_background_cannot_join_different_content(self):
        p=[self.photo('a',[1,0]),self.photo('b',[0,1]),self.photo('c',[1,0])]
        original=np.array([[0,.01,1.5],[.01,0,1.5],[1.5,1.5,0]],dtype=np.float32)
        dist=content_distance(original,p)
        self.assertLess(dist[0,2],.01)
        self.assertGreater(dist[0,1],.5)

    def test_video_distance_unchanged(self):
        p=[self.photo('a',[1,0]),self.photo('b',[0,1])];p[1].kind='video'
        d=np.array([[0,.2],[.2,0]],dtype=np.float32)
        np.testing.assert_array_equal(content_distance(d,p),d)

    def test_conflicting_solid_clothes_cannot_rejoin_in_leftover_refinement(self):
        from core.theme import refine_sets
        p=[self.photo(str(i),[1,0]) for i in range(4)]
        for i,item in enumerate(p):
            item.style='live';item.theme='solo';item.clothing_upper='red' if i<2 else 'blue'
            item.clothing_confidence=1.;item.action='pose';item.action_confidence=.9
        sets,left=refine_sets([],[],list(range(4)),p,np.array([[1.,0.]]*4),2,True)
        self.assertEqual(left,[])
        self.assertEqual(sorted(sorted(s.members) for s in sets),[[0,1],[2,3]])

    def test_condensed_and_square_content_distances_match(self):
        p=[self.photo('a',[1,0]),self.photo('b',[0,1]),self.photo('c',[1,0])]
        for item in p:item.clip_embedding=np.array([1.,0.]);item.semantic_dim=2
        emb=np.array([[1.,0.]]*3,dtype=np.float32)
        w={'semantic':.45,'dino':.35,'color':.12,'pose':.08}
        dense=weighted_distance_matrix(emb,p)
        np.testing.assert_allclose(condensed_distances(emb,p,w),dense[np.triu_indices(3,1)],atol=1e-6)

    def test_people_count_changes_content_distance(self):
        p=[self.photo('a',[1,0]),self.photo('b',[1,0])];p[1].people_count=2
        self.assertGreater(content_distance(np.zeros((2,2)),p)[0,1],.1)

    def test_regions_follow_person_not_background(self):
        image=Image.new('RGB',(200,200),'red')
        image.paste('blue',(50,30,150,105));image.paste('green',(50,105,150,190))
        _,upper,lower=subject_regions(image,[[.25,.15,.75,.95]])
        self.assertEqual(upper.getpixel((upper.width//2,upper.height//2)),(0,0,255))
        self.assertEqual(lower.getpixel((lower.width//2,lower.height//2)),(0,128,0))

    def test_pattern_requires_multiple_saturated_colours(self):
        self.assertFalse(patterned(Image.new('RGB',(100,100),'blue')))
        im=Image.new('RGB',(100,100),'orange');im.paste('green',(50,0,100,100))
        self.assertTrue(patterned(im))

    def test_nsfw_photo_still_allows_ordinary_actions(self):
        classifier=object.__new__(ActionClassifier);classifier._ensure_clip_text=Mock()
        classifier._clip_subset_probs=Mock(return_value=('pose',.9,np.array([.9,.1])))
        catalog=SimpleNamespace(ids=['pose','explicit'],nsfw={'explicit':True})
        photo=self.photo('a',[1,0])
        with patch('core.action.get_action_catalog',return_value=catalog):
            probs,_=classifier.base_probs(photo,True)
        self.assertGreater(probs[0],0)

    def test_siglip_keeps_eos_padding_visible(self):
        import torch
        e=object.__new__(ClipEmbedder);e.load=Mock();e.backend='siglip';e.device='cpu'
        e.tokenizer=SimpleNamespace(encode_batch=lambda labels:[SimpleNamespace(ids=[3,1,1])])
        e._autocast=contextlib.nullcontext;e.model=Mock()
        e.model.get_text_features.return_value=torch.tensor([[1.,0.]])
        e.text_embeddings(['a photo'])
        self.assertNotIn('attention_mask',e.model.get_text_features.call_args.kwargs)

if __name__=='__main__':unittest.main(verbosity=2)
