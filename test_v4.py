import numpy as np
from cctv_v4 import (PersonTracker, GestureState, gesture_b_score, raised_wrist,
                     plausible_landmarks, update_state, parse_args)

def body(x=100):
    b=np.array([x-40,50,x+40,230],float)
    k=np.zeros((17,3),float)
    k[5]=[x-17,110,.95];k[6]=[x+17,110,.95]
    k[7]=[x-20,125,.95];k[8]=[x+20,125,.95]
    k[9]=[x-22,90,.95];k[10]=[x+22,90,.95]
    return b,k

def test_right_wrist_is_raised():
    b,k=body()
    assert raised_wrist(k,'R',b)
    k[10][1]=220
    assert not raised_wrist(k,'R',b)

def test_tracker_retains_id_for_moving_person():
    t=PersonTracker()
    t.update([body(100)],0)
    assert list(t.tracks)==[1]
    t.update([body(112)],12)
    assert list(t.tracks)==[1]
    assert t.tracks[1].last_frame==12

def test_tracker_separates_people():
    t=PersonTracker()
    t.update([body(100),body(500)],0)
    assert len(t.tracks)==2

def test_temporal_no_short_burst():
    s=GestureState()
    for i in range(5):assert not update_state(s,i*.07,True,.85,.85,.55,5.,6)

def test_temporal_one_alert_while_holding():
    s=GestureState();fired=[]
    for i in range(30):
        if update_state(s,i*.067,True,.85,.85,.55,5.,6):fired.append(i)
    assert len(fired)==1

def test_temporal_rearms_after_absence_and_cooldown():
    s=GestureState();alerts=[]
    for i in range(40):
        if update_state(s,i*.067,True,.85,.85,.55,2.,6):alerts.append(i)
    for i in range(40,55):update_state(s,i*.067,False,.85,.85,.55,2.,6)
    for i in range(55,85):
        if update_state(s,i*.067,True,.85,.85,.55,2.,6):alerts.append(i)
    assert len(alerts)==2

def test_independent_person_or_hand_state():
    a,b=GestureState(),GestureState()
    hit_a=hit_b=False
    for i in range(25):
        hit_a |=update_state(a,i*.07,True,.85,.85,.55,5.,6)
        hit_b |=update_state(b,i*.07,False,.85,.85,.55,5.,6)
    assert hit_a and not hit_b

def test_reject_invalid_landmark_shapes():
    assert gesture_b_score(np.ones((21,2)))==0
    assert gesture_b_score(np.zeros((20,2)))==0
    pts=np.zeros((21,2))
    assert not plausible_landmarks(pts,(0,0,100,100),(50,50),50)

def test_not_hardcoded_time_or_person():
    opts=parse_args(['sample.mp4','--output','hasil_testing.mp4','--show'])
    assert opts.show and opts.output=='hasil_testing.mp4'
    assert opts.hold_seconds>.5

def test_mp4_json_pipeline_smoke(tmp_path, monkeypatch):
    """Test actual video read/write and JSON, with AI inference mocked only."""
    import cv2, sys, types, json
    from cctv_v4 import main
    src=tmp_path/'input.mp4';out=tmp_path/'hasil_testing.mp4';rep=tmp_path/'hasil_testing.json'
    w=cv2.VideoWriter(str(src),cv2.VideoWriter_fourcc(*'mp4v'),12,(320,192))
    assert w.isOpened()
    for j in range(10):
        f=np.zeros((192,320,3),dtype=np.uint8)
        cv2.putText(f,str(j),(30,80),cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2)
        w.write(f)
    w.release()
    class EmptyPose:
        def __init__(self,*args):pass
        def predict(self,*args,**kwargs):return [types.SimpleNamespace(boxes=None,keypoints=None)]
    class EmptyHands:
        def __init__(self,**kwargs):pass
        def process(self,*args):return types.SimpleNamespace(multi_hand_landmarks=[])
        def close(self):pass
    monkeypatch.setitem(sys.modules,'ultralytics',types.SimpleNamespace(YOLO=EmptyPose))
    mp=types.SimpleNamespace(solutions=types.SimpleNamespace(hands=types.SimpleNamespace(Hands=EmptyHands)))
    monkeypatch.setitem(sys.modules,'mediapipe',mp)
    main([str(src),'--output',str(out),'--report',str(rep),'--display-width','320'])
    assert out.is_file() and out.stat().st_size>0
    report=json.loads(rep.read_text('utf-8'))
    assert report['processed_frames']==10
    assert report['event_count']==0
    r=cv2.VideoCapture(str(out));assert r.isOpened();ok,_=r.read();r.release();assert ok
