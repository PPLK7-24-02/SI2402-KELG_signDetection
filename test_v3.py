import numpy as np
from cctv_v3 import Tracker, PersonTrack, iou, temporal_update, valid_hand_geometry, parse_args, clipped_box


def person(box,x):
    pts=np.zeros((17,3),float)
    pts[:,0]=x;pts[:,1]=150;pts[:,2]=.8
    return np.array(box,float),pts


def test_iou():
    assert iou([0,0,10,10],[0,0,10,10])==1
    assert iou([0,0,10,10],[100,100,200,200])==0


def test_tracking_preserves_person_ids_when_order_changes():
    t=Tracker()
    t.update([person([0,0,100,200],50),person([250,0,350,200],300)],0)
    before={k:float(v.bbox[0]) for k,v in t.tracks.items()}
    t.update([person([252,0,352,200],302),person([2,0,102,200],52)],12)
    for k,x in before.items():
        assert abs(t.tracks[k].bbox[0]-x)<5


def test_events_only_after_same_person_history():
    kpts=np.zeros((17,3))
    a=PersonTrack(1,np.array([0,0,100,200]),kpts,0)
    b=PersonTrack(2,np.array([200,0,300,200]),kpts,0)
    assert not temporal_update(a,True,.1,3,3,4)
    assert not temporal_update(b,False,.1,3,3,4)
    assert not temporal_update(a,True,.2,3,3,4)
    assert not temporal_update(b,True,.2,3,3,4)
    assert temporal_update(a,True,.3,3,3,4)
    assert not temporal_update(b,True,.3,3,3,4)
    assert not temporal_update(a,True,.4,3,3,4)
    for n in range(3):temporal_update(a,False,.5+n*.1,3,3,4)
    assert not temporal_update(a,True,5.1,3,3,4)
    assert not temporal_update(a,True,5.2,3,3,4)
    assert temporal_update(a,True,5.3,3,3,4)


def test_wrong_wrist_rejected():
    p=np.zeros((21,2))
    p[:,0]=100+np.arange(21)*2
    p[:,1]=100+np.arange(21)*2
    assert not valid_hand_geometry(p,(50,50,200,200),(700,700),80)


def test_parse_defaults_and_crop():
    args=parse_args(['clip.mp4','--show'])
    assert args.show and args.output=='hasil_testing.mp4'
    assert clipped_box(50,50,100,100,100)==(0,0,100,100)
