"""US-19 V4 CCTV candidate SIBI B detector.

NO hardcoded timestamp/subject; candidate alerts require independent human review.
V4 uses YOLO pose -> tracked persons -> per-wrist 4K crops -> MediaPipe ->
landmark sanity, raised-wrist gate, gesture morphology -> per-person temporal state.
"""
from __future__ import annotations
import argparse
import json
import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
import cv2
import numpy as np

EDGES=((0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
       (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),
       (0,17),(17,18),(18,19),(19,20))
FINGERS=((5,6,7,8),(9,10,11,12),(13,14,15,16),(17,18,19,20))

def distance(a,b): return float(np.linalg.norm(np.asarray(a,dtype=float)-np.asarray(b,dtype=float)))
def center(box): return np.array([(box[0]+box[2])/2,(box[1]+box[3])/2],dtype=float)
def area(box): return max(0,float(box[2]-box[0]))*max(0,float(box[3]-box[1]))
def iou(a,b):
    ix=max(0,min(a[2],b[2])-max(a[0],b[0])); iy=max(0,min(a[3],b[3])-max(a[1],b[1]))
    intersection=ix*iy
    return intersection/max(1.,area(a)+area(b)-intersection)

def clipped_square(x,y,r,w,h):
    x0=max(0,int(x-r)); y0=max(0,int(y-r)); x1=min(w,int(x+r)); y1=min(h,int(y+r))
    return (x0,y0,x1,y1) if min(x1-x0,y1-y0)>=42 else None

def raised_wrist(keypoints, side, bbox, tolerance=.16, min_conf=.35):
    """Wrist near/above shoulder level, to reject common resting/phone poses.
    This is an optional *application assumption*, not part of SIBI definition.
    """
    wrist_idx,shoulder_idx=(9,5) if side=='L' else (10,6)
    wrist,shoulder=keypoints[wrist_idx],keypoints[shoulder_idx]
    if min(wrist[2],shoulder[2])<min_conf:return False
    height=max(1.,bbox[3]-bbox[1])
    return bool(wrist[1] <= shoulder[1]+tolerance*height)

def gesture_b_score(points):
    """Return [0,1] shape score; not a validated classifier.

    Uses ratios to palm length, finger straightness, orientation-independent
    finger alignment and separation, thumb tuck, basic landmark plausibility.
    """
    p=np.asarray(points,dtype=float)
    if p.shape!=(21,2) or not np.isfinite(p).all():return 0.
    palm=distance(p[0],p[9])
    if palm<8:return 0.
    # Non-degenerate and approximately anatomical, reject scrambled face/body landmarks.
    palm_width=distance(p[5],p[17]);
    if not .34 <= palm_width/palm <= 1.85:return 0.
    length=[];vecs=[];extended=0
    for mcp,pip,dip,tip in FINGERS:
        seg1=p[pip]-p[mcp];seg2=p[dip]-p[pip];seg3=p[tip]-p[dip]
        l1=np.linalg.norm(seg1);l2=np.linalg.norm(seg2);l3=np.linalg.norm(seg3)
        if min(l1,l2,l3)<palm*.055:return 0.
        # The MCP->tip chain must not fold back on itself.
        v1=p[pip]-p[mcp];v2=p[tip]-p[pip]
        cosine=float(np.dot(v1,v2)/max(1e-6,np.linalg.norm(v1)*np.linalg.norm(v2)))
        far=distance(p[tip],p[0])>1.13*distance(p[pip],p[0])
        ratio=distance(p[tip],p[mcp])/max(1e-6,l1+l2+l3)
        straight=cosine>.76 and ratio>.73 and far
        extended+=int(straight)
        length.append(distance(p[tip],p[mcp]))
        vecs.append(p[tip]-p[mcp])
    if extended!=4:return 0.
    lengths=np.asarray(length)
    if lengths.min()/max(1e-6,lengths.max())<.44:return 0.
    u=vecs[0]/max(1e-6,np.linalg.norm(vecs[0]))
    align=[float(np.dot(u,v)/max(1e-6,np.linalg.norm(v))) for v in vecs[1:]]
    if min(align)<.72:return 0.
    # Adjacent fingers grouped like a letter-B hand, not a wide open fan.
    gaps=np.asarray([distance(p[a],p[b])/palm for a,b in ((8,12),(12,16),(16,20))])
    if max(gaps)>.75:return 0.
    thumb_near=min(distance(p[4],p[5]),distance(p[4],p[9]),distance(p[4],p[13]))/palm
    if thumb_near>1.10:return 0.
    score=.72 + .09*min(1.,max(0.,(min(align)-.72)/.25)) + .08*min(1.,max(0.,(.75-max(gaps))/.5)) + .06*min(1.,max(0.,(1.10-thumb_near)/.8))
    return round(float(min(.99,score)),3)

def plausible_landmarks(points,roi,wrist,radius,min_px=22):
    p=np.asarray(points,dtype=float)
    if p.shape!=(21,2) or not np.isfinite(p).all():return False
    x0,y0,x1,y1=roi
    if p[:,0].min()<x0-4 or p[:,0].max()>x1+4 or p[:,1].min()<y0-4 or p[:,1].max()>y1+4:return False
    size=max(np.ptp(p[:,0]),np.ptp(p[:,1]))
    if not min_px<=size<=1.65*radius:return False
    palm=distance(p[0],p[9]); width=distance(p[5],p[17])
    if not (max(7,min_px*.28)<=palm<=radius*.95):return False
    if width<min_px*.18 or width>radius*.9:return False
    if distance(p[0],wrist)>max(36.,radius*.60):return False
    return True

def orient(rgb,angle):
    if angle==0:return rgb
    if angle==90:return cv2.rotate(rgb,cv2.ROTATE_90_CLOCKWISE)
    if angle==180:return cv2.rotate(rgb,cv2.ROTATE_180)
    if angle==270:return cv2.rotate(rgb,cv2.ROTATE_90_COUNTERCLOCKWISE)
    raise ValueError(angle)

def map_landmarks(landmarks,rect,angle):
    xy=np.asarray([(pt.x,pt.y) for pt in landmarks],dtype=float)
    u,v=xy[:,0],xy[:,1]
    if angle==0:x,y=u,v
    elif angle==90:x,y=v,1-u
    elif angle==180:x,y=1-u,1-v
    elif angle==270:x,y=1-v,u
    else:raise ValueError(angle)
    x0,y0,x1,y1=rect
    return np.column_stack((x0+x*(x1-x0),y0+y*(y1-y0)))

@dataclass
class Track:
    ident:int
    box:np.ndarray
    kps:np.ndarray
    last_frame:int
    # Separate evidence for each hand. Do not combine different hands/people.
    states:dict=field(default_factory=dict)

@dataclass
class GestureState:
    samples:deque=field(default_factory=lambda:deque(maxlen=200))
    active:bool=False
    last_fire:float=-1e9
    last_positive:float=-1e9

class PersonTracker:
    def __init__(self,max_age=72):
        self.tracks={};self.next_id=1;self.max_age=max_age
    def update(self,detections,frame_no):
        choices=[]
        for tid,tr in self.tracks.items():
            if frame_no-tr.last_frame>self.max_age:continue
            for j,(box,kps) in enumerate(detections):
                overlap=iou(box,tr.box)
                normalized=distance(center(box),center(tr.box))/max(35.,math.sqrt(area(tr.box)))
                if overlap>.16 or (overlap>.03 and normalized<.42):
                    choices.append((overlap-.32*normalized,tid,j))
        used_t=set();used_d=set()
        for _,tid,j in sorted(choices,reverse=True):
            if tid in used_t or j in used_d:continue
            b,k=detections[j];tr=self.tracks[tid]
            tr.box=np.asarray(b,dtype=float);tr.kps=np.asarray(k,dtype=float);tr.last_frame=frame_no
            used_t.add(tid);used_d.add(j)
        for j,(b,k) in enumerate(detections):
            if j not in used_d:
                ident=self.next_id;self.next_id+=1
                self.tracks[ident]=Track(ident,np.asarray(b,float),np.asarray(k,float),frame_no)
        for ident,tr in list(self.tracks.items()):
            if frame_no-tr.last_frame>self.max_age:del self.tracks[ident]
        return self.tracks

def wrist_rois(track,width,height,scale=1.25,min_conf=.35,raise_tolerance=.16):
    b=track.box;p=track.kps
    person_w=max(1.,b[2]-b[0]);person_h=max(1.,b[3]-b[1])
    results=[]
    for side,wi,ei in (('L',9,7),('R',10,8)):
        if p[wi][2]<min_conf:continue
        if not raised_wrist(p,side,b,raise_tolerance,min_conf):continue
        wrist=p[wi,:2].astype(float)
        centre=wrist.copy()
        if p[ei][2]>=min_conf:centre+=.09*(wrist-p[ei,:2])
        radius=max(85.,person_w*.32,person_h*.19)*scale
        rect=clipped_square(centre[0],centre[1],radius,width,height)
        if rect:results.append((rect,track.ident,side,wrist,radius))
    return results

def scan_roi(hands,frame,roi_entry,angles,size,min_px,threshold):
    rect,pid,side,wrist,radius=roi_entry
    x0,y0,x1,y1=rect;tile=frame[y0:y1,x0:x1]
    if tile.size==0:return None
    rgb=cv2.cvtColor(cv2.resize(tile,(size,size)),cv2.COLOR_BGR2RGB)
    candidates=[]
    for angle in angles:
        result=hands.process(orient(rgb,angle))
        for lm in result.multi_hand_landmarks or []:
            p=map_landmarks(lm.landmark,rect,angle)
            if not plausible_landmarks(p,rect,wrist,radius,min_px):continue
            score=gesture_b_score(p)
            candidates.append({'person_id':pid,'side':side,'points':p,'score':score,
                               'candidate':score>=threshold,'roi':rect,
                               'wrist_distance':distance(p[0],wrist)})
    if not candidates:return None
    # Nearest actual wrist first, not most "B-like" landmark (reduces false positives).
    candidates.sort(key=lambda a:(a['wrist_distance']/max(1.,radius),-a['score']))
    return candidates[0]

def update_state(state,now,positive,window_seconds=.85,min_ratio=.85,release_seconds=.55,cooldown=5.,min_hits=6):
    """Actual time-based evidence, continuous same-person+same-side samples.
    Require evidence spanning >= window_seconds; never fire from quick burst.
    """
    state.samples.append((float(now),bool(positive)))
    while state.samples and now-state.samples[0][0]>window_seconds+0.12:state.samples.popleft()
    if positive:state.last_positive=now
    # Reset latch only after prolonged *consecutive* absence of B.
    if state.active and now-state.last_positive>=release_seconds:state.active=False
    if state.active or not positive or now-state.last_fire<cooldown:return False
    if len(state.samples)<min_hits:return False
    if now-state.samples[0][0]<window_seconds*.90:return False
    if sum(b for _,b in state.samples)/len(state.samples)<min_ratio:return False
    state.active=True;state.last_fire=now
    return True

def run_pose(pose,frame,imgsz,conf,max_people):
    result=pose.predict(frame,conf=conf,imgsz=imgsz,verbose=False)[0]
    if result.boxes is None or result.keypoints is None:return []
    boxes=result.boxes.xyxy.cpu().numpy()
    kps=result.keypoints.data.cpu().numpy()
    out=[]
    for box,k in zip(boxes,kps):
        if len(k)>=17 and area(box)>1200:out.append((box,k))
    out.sort(key=lambda e:area(e[0]),reverse=True)
    return out[:max_people]

def draw(frame,tracks,rois,found,events,time_s,alert,display_width,threshold):
    scale=display_width/frame.shape[1]
    vis=cv2.resize(frame,(display_width,round(frame.shape[0]*scale)))
    xy=lambda p:(int(p[0]*scale),int(p[1]*scale))
    for tr in tracks.values():
        cv2.rectangle(vis,xy(tr.box[:2]),xy(tr.box[2:]),(230,160,40),2)
        cv2.putText(vis,f'PERSON {tr.ident}',xy((tr.box[0],max(45.,tr.box[1]-10))),cv2.FONT_HERSHEY_SIMPLEX,.58,(255,235,100),2)
    for rect,_,_,_,_ in rois:cv2.rectangle(vis,xy(rect[:2]),xy(rect[2:]),(200,140,70),1)
    for hit in found:
        green=hit['candidate'];color=(30,230,30) if green else (0,210,255)
        for a,b in EDGES:cv2.line(vis,xy(hit['points'][a]),xy(hit['points'][b]),color,2)
        for pt in hit['points']:cv2.circle(vis,xy(pt),2,color,-1)
        wrist=xy(hit['points'][0]);cv2.putText(vis,f"ID{hit['person_id']}{hit['side']} B? {hit['score']:.2f}" if green else f"ID{hit['person_id']}{hit['side']} HAND",
                           (wrist[0]+4,max(48,wrist[1]-9)),cv2.FONT_HERSHEY_SIMPLEX,.52,color,2)
    cv2.rectangle(vis,(0,0),(display_width,43),(20,20,20),-1)
    caption=f'US-19 V4 | {time_s:.2f}s | PEOPLE {len(tracks)} | HANDS {len(found)} | CANDIDATES {len(events)}'
    cv2.putText(vis,caption,(8,29),cv2.FONT_HERSHEY_SIMPLEX,.61,(0,255,255),2)
    if alert is not None:
        cv2.rectangle(vis,(0,43),(display_width,91),(0,0,165),-1)
        cv2.putText(vis,f'POTENTIAL B - PERSON {alert[0]} {alert[1]} - REVIEW',
                    (8,75),cv2.FONT_HERSHEY_SIMPLEX,.72,(255,255,255),2)
    return vis

def parse_args(argv=None):
    p=argparse.ArgumentParser(description='US-19 V4: tracked CCTV B candidate detector (no hardcoded alert)')
    p.add_argument('video',help='MP4 input path')
    p.add_argument('--show',action='store_true',help='Display detection while processing (Q exits)')
    p.add_argument('--output',default='hasil_testing.mp4')
    p.add_argument('--report',default='hasil_testing.json')
    p.add_argument('--pose-model',default='yolo11n-pose.pt')
    p.add_argument('--pose-imgsz',type=int,default=1280)
    p.add_argument('--pose-confidence',type=float,default=.35)
    p.add_argument('--max-people',type=int,default=8)
    p.add_argument('--every',type=int,default=4)
    p.add_argument('--pose-every',type=int,default=3)
    p.add_argument('--roi-scale',type=float,default=1.25)
    p.add_argument('--roi-size',type=int,default=512)
    p.add_argument('--rotations',default='0,90,270')
    p.add_argument('--min-hand-px',type=int,default=22)
    p.add_argument('--gesture-threshold',type=float,default=.77)
    p.add_argument('--hold-seconds',type=float,default=.85)
    p.add_argument('--hold-ratio',type=float,default=.85)
    p.add_argument('--release-seconds',type=float,default=.55)
    p.add_argument('--cooldown-seconds',type=float,default=5.)
    p.add_argument('--raised-tolerance',type=float,default=.16,
                   help='Allowed wrist below shoulder, fraction of person bounding box height')
    p.add_argument('--display-width',type=int,default=1280)
    p.add_argument('--debug-crops',action='store_true')
    p.add_argument('--debug-limit',type=int,default=25)
    args=p.parse_args(argv)
    if args.every<1 or args.pose_every<1 or args.roi_size<128 or args.display_width<320:p.error('Invalid frame/ROI/display setting')
    if not 0<args.hold_ratio<=1 or not 0<args.gesture_threshold<=1:p.error('Invalid threshold or ratio')
    if args.hold_seconds<=0 or args.release_seconds<=0 or args.cooldown_seconds<0:p.error('Invalid temporal setting')
    angles=[int(x.strip()) for x in args.rotations.split(',')]
    if not angles or any(x not in (0,90,180,270) for x in angles):p.error('Invalid rotations')
    args.angles=angles
    return args

def main(argv=None):
    args=parse_args(argv)
    path=Path(args.video)
    if not path.is_file():raise SystemExit(f'Video tidak ditemukan: {path}')
    if path.resolve()==Path(args.output).resolve():raise SystemExit('Output MP4 harus berbeda dari input!')
    try:
        from ultralytics import YOLO
        import mediapipe as mp
    except ImportError as exc:raise SystemExit('Install dependency dengan: python -m pip install -r requirements_v4.txt') from exc
    cap=cv2.VideoCapture(str(path))
    if not cap.isOpened():raise SystemExit('Tidak bisa membuka video')
    fps=cap.get(cv2.CAP_PROP_FPS) or 30.
    width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pose=YOLO(args.pose_model)
    hands=mp.solutions.hands.Hands(static_image_mode=True,max_num_hands=2,
             min_detection_confidence=.55,min_tracking_confidence=.45)
    Path(args.output).parent.mkdir(parents=True,exist_ok=True)
    writer=cv2.VideoWriter(args.output,cv2.VideoWriter_fourcc(*'mp4v'),fps,
                           (args.display_width,round(height*args.display_width/width)))
    if not writer.isOpened():raise SystemExit('Gagal membuka penulis MP4')
    tracker=PersonTracker(max_age=max(35,args.every*args.pose_every*4))
    rois=[];found=[];events=[];frame_no=0;written=0
    last_overlay=(-1e9,None);debug_saved=0
    debug_dir=Path('debug_tangan_v4')
    if args.debug_crops:debug_dir.mkdir(exist_ok=True)
    expected_sample_period=args.every/fps
    min_hits=max(3,math.ceil(args.hold_seconds/expected_sample_period*.65))
    print(f'[INPUT] {width}x{height}, {fps:.2f} fps, {total} frames | NO hardcoded times or persons',flush=True)
    print(f'[FILTER] raised_wrist=True, B_score>={args.gesture_threshold}, hold={args.hold_seconds}s, min_hits={min_hits}',flush=True)
    try:
        while True:
            ok,frame=cap.read()
            if not ok:break
            now=frame_no/fps
            if frame_no%args.every==0:
                tick=frame_no//args.every
                if tick%args.pose_every==0 or not tracker.tracks:
                    tracker.update(run_pose(pose,frame,args.pose_imgsz,args.pose_confidence,args.max_people),frame_no)
                fresh=[tr for tr in tracker.tracks.values() if frame_no-tr.last_frame<=args.every*args.pose_every*2]
                rois=[];found=[]
                for tr in fresh:rois.extend(wrist_rois(tr,width,height,args.roi_scale,raise_tolerance=args.raised_tolerance))
                for entry in rois:
                    hit=scan_roi(hands,frame,entry,args.angles,args.roi_size,args.min_hand_px,args.gesture_threshold)
                    if hit is not None:found.append(hit)
                # One detection per person+side, no overlapping ROI votes.
                by_hand={}
                for hit in found:
                    key=(hit['person_id'],hit['side'])
                    if key not in by_hand or hit['wrist_distance']<by_hand[key]['wrist_distance']:by_hand[key]=hit
                found=list(by_hand.values())
                found_keys={k for k,h in by_hand.items() if h['candidate']}
                fresh_ids={tr.ident for tr in fresh}
                for tr in fresh:
                    for side in ('L','R'):
                        state=tr.states.setdefault(side,GestureState())
                        positive=(tr.ident,side) in found_keys
                        if update_state(state,now,positive,args.hold_seconds,args.hold_ratio,
                                        args.release_seconds,args.cooldown_seconds,min_hits):
                            hit=by_hand[(tr.ident,side)]
                            event={'time_seconds':round(now,3),'person_id':tr.ident,'hand':side,
                                   'event_type':'POTENTIAL_SIBI_B_REVIEW','verified':False,
                                   'score':hit['score'],'method':'pose+raised_wrist+landmark_geometry+temporal_v4'}
                            events.append(event);last_overlay=(now,(tr.ident,side))
                            print(f"[REVIEW] Candidate person {tr.ident} {side} at {now:.2f}s, score={hit['score']:.2f}",flush=True)
                if args.debug_crops and debug_saved<args.debug_limit:
                    for hit in found:
                        if debug_saved>=args.debug_limit:break
                        if not hit['candidate'] and debug_saved>=3:continue
                        x0,y0,x1,y1=hit['roi'];crop=frame[y0:y1,x0:x1]
                        name=f"frame{frame_no}_person{hit['person_id']}_{hit['side']}_s{hit['score']:.2f}.jpg"
                        cv2.imwrite(str(debug_dir/name),crop);debug_saved+=1
            overlay=last_overlay[1] if now-last_overlay[0]<1.25 else None
            vis=draw(frame,tracker.tracks,rois,found,events,now,overlay,args.display_width,args.gesture_threshold)
            writer.write(vis);written+=1
            if args.show:
                cv2.imshow('US-19 V4 - Q untuk stop',vis)
                if cv2.waitKey(1)&0xFF==ord('q'):break
            if frame_no%180==0:
                print(f'[PROGRESS] {frame_no}/{total} {now:.1f}s | people={len(tracker.tracks)} hands={len(found)} candidates={len(events)}',flush=True)
            frame_no+=1
    finally:
        cap.release();writer.release();hands.close()
        if args.show:cv2.destroyAllWindows()
        report={'input':str(path),'output':str(Path(args.output).resolve()),'processed_frames':written,
                'source_fps':fps,'event_count':len(events),'events':events,
                'mode':'v4_pose_tracking_geometry_temporal','trained_model':False,
                'automatic_pass_fail':False,'verified_events':0,
                'settings':{'raised_tolerance':args.raised_tolerance,'gesture_threshold':args.gesture_threshold,
                            'hold_seconds':args.hold_seconds,'hold_ratio':args.hold_ratio,
                            'release_seconds':args.release_seconds,'cooldown_seconds':args.cooldown_seconds},
                'note':'Candidates need human review. Same video is not independent accuracy testing.'}
        Path(args.report).parent.mkdir(parents=True,exist_ok=True)
        Path(args.report).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print(f'[DONE] {args.output} | {args.report} | unverified candidates={len(events)}',flush=True)

if __name__=='__main__':main()
