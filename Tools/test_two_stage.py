"""Regression tests for garment masks and conservative secondary assignments."""
from __future__ import annotations
import sys,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'App'))
import numpy as np
from PIL import Image
from core.garments import masked_region,garment_colors,person_crop
from core.clothing import resolve_pixel_color
from core.distances import condensed_distances
from core.models import Photo
from core.content_sets import two_stage_sets,outfit_distances,blend_centered,centering_strength

class TwoStageTests(unittest.TestCase):
    def photos(self,n):
        return [Photo(Path(str(i)),str(i),0.,0,content_embedding=np.array([1.,0.]),people_count=1) for i in range(n)]

    def run_distances(self,d):
        p=self.photos(len(d))
        with patch('core.content_sets.outfit_distances',return_value=np.asarray(d,dtype=np.float32)):
            sets,left=two_stage_sets(p,list(range(len(p))))
        return sets,left,p

    def test_mask_excludes_skin_and_background(self):
        image=Image.new('RGB',(20,20),'green');image.paste('red',(7,7,13,13))
        labels=np.zeros((20,20),dtype=int);labels[7:13,7:13]=4;labels[:5]=11
        region,confidence,hist,_=masked_region(image,labels,np.ones((20,20)),(4,7))
        pixels=np.asarray(region)
        self.assertFalse(((pixels==[0,128,0]).all(axis=2)).any())
        self.assertGreater(confidence,.9);self.assertAlmostEqual(float(hist.sum()),1.,places=5)

    def test_absent_garment_has_no_colour_evidence(self):
        _,confidence,hist,_=masked_region(Image.new('RGB',(20,20),'pink'),np.full((20,20),11),np.ones((20,20)),(4,7))
        self.assertEqual(confidence,0.);self.assertEqual(hist.sum(),0.)

    def test_three_photo_core_is_retained_as_review_candidate(self):
        d=np.full((3,3),.1);np.fill_diagonal(d,0)
        sets,left,_=self.run_distances(d)
        self.assertEqual(left,[]);self.assertEqual(len(sets),1);self.assertTrue(sets[0].review_required)

    def test_leftover_needs_support_from_multiple_core_members(self):
        d=np.full((4,4),.1);d[3,:3]=d[:3,3]=[.21,.23,.24];np.fill_diagonal(d,0)
        sets,left,p=self.run_distances(d)
        self.assertEqual(left,[]);self.assertEqual(sets[0].members,[0,1,2,3]);self.assertIn('опорных',p[3].assignment_reason)

    def test_single_good_edge_cannot_join_a_group(self):
        d=np.full((4,4),.1);d[3,:3]=d[:3,3]=[.05,.4,.4];np.fill_diagonal(d,0)
        _,left,_=self.run_distances(d);self.assertEqual(left,[3])

    def test_ambiguous_candidate_stays_out(self):
        d=np.full((7,7),.5);d[:3,:3]=.1;d[3:6,3:6]=.1
        d[6,:6]=.23;d[:6,6]=.23;np.fill_diagonal(d,0)
        sets,left,_=self.run_distances(d)
        self.assertEqual(left,[6]);self.assertEqual(len(sets),2)

    def test_attachments_do_not_become_new_anchors(self):
        d=np.full((5,5),.1);d[3,:3]=d[:3,3]=.22;d[4,:3]=d[:3,4]=.35;d[3,4]=d[4,3]=.05;np.fill_diagonal(d,0)
        sets,left,_=self.run_distances(d);self.assertIn(4,left);self.assertIn(3,sets[0].members)

    def test_pixel_colours_ignore_everything_outside_the_garment(self):
        image=Image.new('RGB',(40,40),(20,120,40));image.paste((200,20,30),(10,10,30,30))
        labels=np.zeros((40,40),dtype=int);labels[10:30,10:30]=4
        shares=garment_colors(image,labels,np.ones((40,40)),(4,7))
        self.assertEqual(next(iter(shares)),'red');self.assertGreater(shares['red'],.95)
        self.assertEqual(garment_colors(image,labels,np.ones((40,40)),(5,6)),{})

    def test_common_colours_are_named_as_people_name_them(self):
        labels=np.full((20,20),4)
        for rgb,name in (((15,15,17),'black'),((245,245,245),'white'),((128,128,130),'gray'),((214,182,150),'beige'),
                         ((90,55,35),'brown'),((200,20,30),'red'),((245,160,190),'pink'),((250,140,20),'orange'),
                         ((245,220,40),'yellow'),((30,130,50),'green'),((30,70,190),'blue'),((120,50,160),'purple'),((150,150,208),'purple')):
            shares=garment_colors(Image.new('RGB',(20,20),rgb),labels,np.ones((20,20)),(4,))
            self.assertEqual(next(iter(shares)),name,rgb)

    def test_pixels_decide_colour_and_siglip_only_patterns(self):
        self.assertEqual(resolve_pixel_color({'red':.9},'pink',.8,False),('red',.9))
        self.assertEqual(resolve_pixel_color({'blue':.8},'denim',.8,False)[0],'denim')
        self.assertEqual(resolve_pixel_color({'white':.62,'red':.3},'white',.8,True)[0],'multicolor')
        self.assertEqual(resolve_pixel_color({'white':.4,'gray':.4},'green',.9,False),('',0.))

    def test_person_crop_keeps_whole_image_without_boxes(self):
        image=Image.new('RGB',(200,100));self.assertIs(person_crop(image,[]),image)
        self.assertEqual(person_crop(image,[[.25,.2,.75,.8]]).size,(113,68))

    def test_centering_preserves_distribution_and_skips_small_folders(self):
        rng=np.random.default_rng(1);photos=self.photos(50);shared=np.ones(16)*4
        for i,p in enumerate(photos):p.content_embedding=shared+np.eye(16)[i%5]+rng.normal(0,.05,16)
        noise=rng.random((50,50));base=((noise+noise.T)/2).astype(np.float32);np.fill_diagonal(base,0)
        result=blend_centered(base,photos);upper=np.triu_indices(50,1)
        np.testing.assert_allclose(np.sort(result[upper]),np.sort(base[upper]),atol=1e-6)
        same=(upper[0]%5)==(upper[1]%5)
        self.assertLess(result[upper][same].mean(),base[upper][same].mean()-.1)
        self.assertEqual(centering_strength(10),0.)
        small=base[:10,:10];self.assertIs(blend_centered(small,photos[:10]),small)

    def test_confident_colour_conflict_survives_centering(self):
        rng=np.random.default_rng(2);photos=self.photos(50)
        for p in photos:
            p.content_embedding=np.ones(16)+rng.normal(0,.02,16);p.clothing_upper='red';p.clothing_upper_confidence=.95
        photos[1].clothing_upper='green'
        self.assertGreaterEqual(outfit_distances(photos)[0,1],.45)
        photos[1].clothing_upper_confidence=.6
        self.assertLess(outfit_distances(photos)[0,1],.45)

    def test_whole_frame_colour_and_pose_do_not_separate_videos(self):
        vectors=np.array([[1.,0.,1.,0.]]*2,dtype=np.float32)
        def distance(kind):
            pair=[Photo(Path(str(i)),str(i),0.,0,kind=kind,clothing_color=c,pose=q,clip_embedding=np.array([1.,0.],dtype=np.float32))
                  for i,(c,q) in enumerate((('red','front'),('blue','back')))]
            return float(condensed_distances(vectors,pair,{'semantic':.45})[0])
        self.assertAlmostEqual(distance('video'),0.,places=5);self.assertGreater(distance('photo'),.2)

if __name__=='__main__':unittest.main(verbosity=2)
