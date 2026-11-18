"""SAFE SPACE US-19 V3 — CCTV MP4 -> YOLO pose -> wrist crop -> MediaPipe.

A candidate is NOT an emergency verdict. All detections need human review.
No ML training or evaluation claims; no special-cased timestamp or person.
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

LINKS = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
         (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),
         (0,17),(17,18),(18,19),(19,20)]
FINGERS = ((5,6,7,8),(9,10,11,12),(13,14,15,16),(17,18,19,20))


def dist(a, b):
    return float(np.linalg.norm(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))


def iou(a, b):
    x0=max(a[0],b[0]); y0=max(a[1],b[1]); x1=min(a[2],b[2]); y1=min(a[3],b[3])
    overlap=max(0.,x1-x0)*max(0.,y1-y0)
    area_a=max(0.,a[2]-a[0])*max(0.,a[3]-a[1])
    area_b=max(0.,b[2]-b[0])*max(0.,b[3]-b[1])
    return overlap/max(1e-6,area_a+area_b-overlap)


def boxcenter(b):
    return np.array([(b[0]+b[2])/2,(b[1]+b[3])/2],dtype=float)


def geometry_b(points):
    """Conservative *candidate* heuristic, NOT an SIBI-certified classifier.

    Uses inter-finger angles, extension, near-parallel fingers, finger proximity,
    and tucked thumb. Perspective & occlusion can still cause errors.
    """
    p=np.asarray(points,dtype=float)
    if p.shape!=(21,2) or not np.isfinite(p).all():return False
    palm=max(dist(p[0],p[9]),1e-6)
    count=0
    vectors=[]
    for mcp,pip,dip,tip in FINGERS:
        v1=p[pip]-p[mcp]; v2=p[tip]-p[pip]
        cos=np.dot(v1,v2)/max(1e-8,np.linalg.norm(v1)*np.linalg.norm(v2))
        extended=dist(p[tip],p[0]) > 1.12*dist(p[pip],p[0])
        straight=cos > .64
        count+=int(straight and extended)
        vectors.append(p[tip]-p[mcp])
    close=all(dist(p[a],p[b]) < coeff*palm for a,b,coeff in
              [(8,12,.78),(12,16,.78),(16,20,.90)])
    aligned=all(np.dot(vectors[0],v)/max(1e-6,np.linalg.norm(vectors[0])*np.linalg.norm(v))>.68
                for v in vectors[1:])
    thumb_folded=(dist(p[4],p[5])<1.04*palm or dist(p[4],p[9])<.94*palm)
    return count==4 and close and aligned and thumb_folded


def rotate_input(rgb, rotation):
    if rotation==0:return rgb
    if rotation==90:return cv2.rotate(rgb,cv2.ROTATE_90_CLOCKWISE)
    if rotation==180:return cv2.rotate(rgb,cv2.ROTATE_180)
    if rotation==270:return cv2.rotate(rgb,cv2.ROTATE_90_COUNTERCLOCKWISE)
    raise ValueError(rotation)


def to_frame_points(landmarks, rect, rotation):
    x0,y0,x1,y1=rect
    coords=np.asarray([(p.x,p.y) for p in landmarks],dtype=float)
    u,v=coords[:,0],coords[:,1]
    if rotation==0:x,y=u,v
    elif rotation==90:x,y=v,1-u
    elif rotation==180:x,y=1-u,1-v
    elif rotation==270:x,y=1-v,u
    else:raise ValueError(rotation)
    return np.column_stack((x0+x*(x1-x0),y0+y*(y1-y0)))


def clipped_box(cx,cy,r,W,H):
    x0=max(0,int(cx-r)); y0=max(0,int(cy-r))
    x1=min(W,int(cx+r)); y1=min(H,int(cy+r))
    return (x0,y0,x1,y1) if min(x1-x0,y1-y0)>36 else None


@dataclass
class PersonTrack:
    ident:int
    bbox:np.ndarray
    kpts:np.ndarray
    last_seen:int
    history:deque=field(default_factory=lambda:deque(maxlen=16))
    last_alert:float=-1e6
    last_candidate:bool=False


class Tracker:
    """Greedy spatial matching; IDs are local video identifiers, not identities."""
    def __init__(self, max_missing_frames=60):
        self.tracks={};self.next_id=1;self.max_missing_frames=max_missing_frames

    def update(self, detections, frame_idx):
        # Match existing tracks to boxes with overlap or close normalized centres.
        choices=[]
        for tid,tr in self.tracks.items():
            a=tr.bbox
            for j,(b,_) in enumerate(detections):
                overlap=iou(a,b)
                denom=max(35.,np.hypot(a[2]-a[0],a[3]-a[1]))
                closeness=dist(boxcenter(a),boxcenter(b))/denom
                if overlap>=.10 or closeness<.27:
                    choices.append((overlap-.25*closeness,tid,j))
        assigned_t=set();assigned_d=set()
        for _,tid,j in sorted(choices,reverse=True):
            if tid in assigned_t or j in assigned_d:continue
            b,k=detections[j];t=self.tracks[tid]
            t.bbox=np.asarray(b,dtype=float);t.kpts=np.asarray(k,dtype=float);t.last_seen=frame_idx
            assigned_t.add(tid);assigned_d.add(j)
        for j,(b,k) in enumerate(detections):
            if j not in assigned_d:
                tid=self.next_id;self.next_id+=1
                self.tracks[tid]=PersonTrack(tid,np.asarray(b,dtype=float),np.asarray(k,dtype=float),frame_idx)
        for tid,t in list(self.tracks.items()):
            if frame_idx-t.last_seen>self.max_missing_frames:del self.tracks[tid]
        return self.tracks


def person_hand_rois(track,W,H,scale=1.0, min_pose_conf=.27):
    """Each ROI belongs to ONE person and wrist; never merge between people."""
    b=track.bbox;p=track.kpts
    pw=max(1.,b[2]-b[0]);ph=max(1.,b[3]-b[1])
    rois=[]
    for side,widx,eidx in [('L',9,7),('R',10,8)]:
        wrist=p[widx];elbow=p[eidx]
        if wrist[2]<min_pose_conf:continue
        cx,cy=float(wrist[0]),float(wrist[1])
        if elbow[2]>=min_pose_conf:
            cx+=.08*(wrist[0]-elbow[0]);cy+=.08*(wrist[1]-elbow[1])
        radius=max(95.,pw*.30,ph*.18)*scale
        rect=clipped_box(cx,cy,radius,W,H)
        if rect:rois.append((rect,track.ident,side,(float(wrist[0]),float(wrist[1])),radius))
    return rois


def valid_hand_geometry(points,roi,wrist,radius,min_hand_px=18):
    """Reject implausible/floating MediaPipe landmarks; wrist proximity matters."""
    p=np.asarray(points,dtype=float)
    if p.shape!=(21,2) or not np.isfinite(p).all():return False
    x0,y0,x1,y1=roi
    if (p[:,0].min()<x0-3 or p[:,0].max()>x1+3 or
            p[:,1].min()<y0-3 or p[:,1].max()>y1+3):return False
    width=np.ptp(p[:,0]);height=np.ptp(p[:,1])
    if max(width,height)<min_hand_px:return False
    if max(width,height)>1.6*radius:return False
    # A reliable pose wrist should be close to MediaPipe's landmark 0.
    # Moderately tolerant to CCTV perspective and YOLO pose uncertainty.
    if dist(p[0],wrist)>max(60.,radius*.74):return False
    palm=dist(p[0],p[9])
    if not (min_hand_px*.23 <= palm <= radius*.95):return False
    return True


def scan_one_roi(hands,frame,entry,rotations,size,hand_min_px):
    rect,pid,side,wrist,radius=entry
    x0,y0,x1,y1=rect
    tile=frame[y0:y1,x0:x1]
    if tile.size==0:return None
    rgb=cv2.cvtColor(cv2.resize(tile,(size,size)),cv2.COLOR_BGR2RGB)
    accepted=[]
    for rotation in rotations:
        result=hands.process(rotate_input(rgb,rotation))
        for landmark in result.multi_hand_landmarks or []:
            points=to_frame_points(landmark.landmark,rect,rotation)
            if not valid_hand_geometry(points,rect,wrist,radius,hand_min_px):continue
            accepted.append((points,geometry_b(points),dist(points[0],wrist)))
    if not accepted:return None
    # Prefer a genuine B candidate, otherwise nearest-wrist hand. Dedup rotations.
    points,is_b,_=min(accepted,key=lambda x:(not x[1],x[2]))
    return {'person_id':pid,'side':side,'points':points,'is_b':bool(is_b),'roi':rect}


def temporal_update(track,has_b,seconds,hold_samples,min_positive,cooldown):
    """Only same-person samples count; events fire once per persistent gesture."""
    if track.history.maxlen != hold_samples:
        track.history=deque(track.history,maxlen=hold_samples)
    track.history.append(bool(has_b))
    if len(track.history)<hold_samples:return False
    positive=sum(track.history)
    stable=positive>=min_positive and bool(has_b)
    fired=stable and seconds-track.last_alert>=cooldown and not track.last_candidate
    if fired:track.last_alert=seconds
    # Re-arm only when gesture has been absent long enough.
    if positive==0:track.last_candidate=False
    elif stable:track.last_candidate=True
    return fired


def detect_people(pose,frame,sz,max_people,conf):
    res=pose.predict(frame,conf=conf,imgsz=sz,verbose=False)[0]
    if res.boxes is None or res.keypoints is None:return []
    boxes=res.boxes.xyxy.cpu().numpy();keypoints=res.keypoints.data.cpu().numpy()
    det=[]
    for box,k in zip(boxes,keypoints):
        if k.shape[0]>=17:det.append((box,k))
    # Keep people over minimum area and prioritize larger ones, not centre only.
    det.sort(key=lambda bk:(bk[0][2]-bk[0][0])*(bk[0][3]-bk[0][1]),reverse=True)
    return det[:max_people]


def annotate(frame,tracks,rois,found,event_count,sec,alert_id,scale):
    out=cv2.resize(frame,(int(frame.shape[1]*scale),int(frame.shape[0]*scale)))
    def point(xy):return (int(xy[0]*scale),int(xy[1]*scale))
    for t in tracks.values():
        a=t.bbox
        cv2.rectangle(out,point(a[:2]),point(a[2:]),(255,155,30),2)
        cv2.putText(out,f'PERSON ID {t.ident}',point((a[0],max(30,a[1]-12))),
                    cv2.FONT_HERSHEY_SIMPLEX,.65,(255,220,80),2)
    for rect,pid,side,_,_ in rois:
        cv2.rectangle(out,point(rect[:2]),point(rect[2:]),(255,190,60),1)
    for item in found:
        p=item['points'];color=(0,255,0) if item['is_b'] else (0,215,255)
        for x,y in LINKS:cv2.line(out,point(p[x]),point(p[y]),color,2)
        for pt in p:cv2.circle(out,point(pt),2,color,-1)
        anchor=point(p[0]);cv2.putText(out,f"ID {item['person_id']} {'B?' if item['is_b'] else 'HAND'}",
                   (anchor[0]+5,max(20,anchor[1]-12)),cv2.FONT_HERSHEY_SIMPLEX,.5,color,2)
    header=f'US-19 V3 | {sec:.2f}s | PEOPLE {len(tracks)} | HANDS {len(found)} | EVENTS {event_count}'
    cv2.rectangle(out,(0,0),(out.shape[1],42),(25,25,25),-1)
    cv2.putText(out,header,(9,28),cv2.FONT_HERSHEY_SIMPLEX,.67,(0,255,255),2)
    if alert_id is not None:
        cv2.rectangle(out,(0,42),(out.shape[1],88),(0,0,180),-1)
        cv2.putText(out,f'POTENTIAL B - PERSON ID {alert_id} - VERIFY',
                    (10,75),cv2.FONT_HERSHEY_SIMPLEX,.78,(255,255,255),2)
    return out


def parse_args(argv=None):
    ap=argparse.ArgumentParser(description='US-19 V3 person tracking + wrist-bound hand sign review')
    ap.add_argument('video',help='Input MP4; NOT a webcam index')
    ap.add_argument('--show',action='store_true',help='Open live processing window, press Q to stop')
    ap.add_argument('--output',default='hasil_testing.mp4')
    ap.add_argument('--report',default='hasil_testing.json')
    ap.add_argument('--pose-model',default='yolo11n-pose.pt')
    ap.add_argument('--pose-imgsz',type=int,default=1280)
    ap.add_argument('--pose-confidence',type=float,default=.25)
    ap.add_argument('--max-people',type=int,default=8)
    ap.add_argument('--every',type=int,default=4,help='Process hands every N video frames')
    ap.add_argument('--pose-every',type=int,default=3,help='Update YOLO every N processed frames')
    ap.add_argument('--roi-scale',type=float,default=1.2)
    ap.add_argument('--roi-size',type=int,default=512)
    ap.add_argument('--rotations',default='0,90,270')
    ap.add_argument('--min-hand-px',type=int,default=18)
    ap.add_argument('--hold-seconds',type=float,default=.40)
    ap.add_argument('--hold-ratio',type=float,default=.80)
    ap.add_argument('--cooldown-seconds',type=float,default=4.0)
    ap.add_argument('--display-width',type=int,default=1280)
    ap.add_argument('--debug-crops',action='store_true',help='Save example hand crop images for inspection')
    ap.add_argument('--debug-limit',type=int,default=20)
    args=ap.parse_args(argv)
    if args.every<1 or args.pose_every<1 or args.roi_size<64 or args.display_width<200:ap.error('Invalid step/ROI/display settings')
    if not 0<args.hold_ratio<=1:ap.error('--hold-ratio must be in (0,1]')
    rots=[int(v.strip()) for v in args.rotations.split(',')]
    if not rots or any(v not in (0,90,180,270) for v in rots):ap.error('Only 0,90,180,270 rotations')
    args.rotations_list=rots
    return args


def main(argv=None):
    args=parse_args(argv)
    video=Path(args.video)
    if not video.is_file():raise SystemExit(f'VIDEO NOT FOUND: {video}')
    try:
        from ultralytics import YOLO
        import mediapipe as mp
    except ImportError as e:
        raise SystemExit('Install: python -m pip install -r requirements_v3.txt') from e
    capture=cv2.VideoCapture(str(video))
    if not capture.isOpened():raise SystemExit('Cannot open video')
    fps=capture.get(cv2.CAP_PROP_FPS) or 30.
    width=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH));height=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total=int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    scale=args.display_width/width
    output_size=(args.display_width,round(height*scale))
    pose=YOLO(args.pose_model)
    # Compatibility with MediaPipe 0.10.21 solutions API, Python 3.11.
    hands=mp.solutions.hands.Hands(static_image_mode=True,max_num_hands=2,
                                   min_detection_confidence=.46,min_tracking_confidence=.40)
    writer=cv2.VideoWriter(args.output,cv2.VideoWriter_fourcc(*'mp4v'),fps,output_size)
    if not writer.isOpened():raise SystemExit('Cannot open MP4 writer')
    tracker=Tracker(max_missing_frames=max(40,args.every*args.pose_every*3))
    history_size=max(2,round(args.hold_seconds*fps/args.every))
    positives=max(1,int(np.ceil(args.hold_ratio*history_size)))
    events=[];found=[];rois=[];frame_idx=0;written=0;last_alert_overlay=(-1e6,None)
    debug_dir=Path('debug_tangan_v3');saved_debug=0
    if args.debug_crops:debug_dir.mkdir(exist_ok=True)
    print(f'[INPUT] {video} | {width}x{height} | {fps:.1f} fps | {total} frames',flush=True)
    print(f'[CONFIG] samples/person={history_size}, required B={positives}, no hardcoded subject/time',flush=True)
    try:
        while True:
            ok,frame=capture.read()
            if not ok:break
            seconds=frame_idx/fps
            if frame_idx%args.every==0:
                tick=frame_idx//args.every
                if tick%args.pose_every==0 or not tracker.tracks:
                    detections=detect_people(pose,frame,args.pose_imgsz,args.max_people,args.pose_confidence)
                    tracker.update(detections,frame_idx)
                rois=[]
                for track in tracker.tracks.values():
                    if frame_idx-track.last_seen<=args.every*args.pose_every*2:
                        rois.extend(person_hand_rois(track,width,height,args.roi_scale))
                found=[]
                for entry in rois:
                    hit=scan_one_roi(hands,frame,entry,args.rotations_list,args.roi_size,args.min_hand_px)
                    if hit is None:continue
                    # A pair of wrist ROIs can overlap; keep max one same-person hand per side.
                    found.append(hit)
                    if args.debug_crops and saved_debug<args.debug_limit and (hit['is_b'] or saved_debug<3):
                        x0,y0,x1,y1=hit['roi'];tile=frame[y0:y1,x0:x1]
                        cv2.imwrite(str(debug_dir/f"frame{frame_idx}_person{hit['person_id']}_{hit['side']}_B{int(hit['is_b'])}.jpg"),tile)
                        saved_debug+=1
                candidate_ids={h['person_id'] for h in found if h['is_b']}
                for pid,track in list(tracker.tracks.items()):
                    if frame_idx-track.last_seen>args.every*args.pose_every*2:continue
                    if temporal_update(track,pid in candidate_ids,seconds,history_size,positives,args.cooldown_seconds):
                        events.append({'time_seconds':round(seconds,3),'person_id':pid,
                                       'event_type':'POTENTIAL_SIBI_B_REVIEW',
                                       'verified':False,'method':'pose+wrist+geometry+temporal'})
                        last_alert_overlay=(seconds,pid)
                        print(f'[REVIEW] Potential B on person ID {pid} at {seconds:.2f}s',flush=True)
            show_alert=last_alert_overlay[1] if seconds-last_alert_overlay[0]<1.5 else None
            vis=annotate(frame,tracker.tracks,rois,found,len(events),seconds,show_alert,scale)
            writer.write(vis);written+=1
            if args.show:
                cv2.imshow('US-19 V3 - press Q to stop',vis)
                if cv2.waitKey(1)&0xFF==ord('q'):break
            if frame_idx%180==0:
                print(f'[PROGRESS] {frame_idx}/{total} | {seconds:.1f}s | people={len(tracker.tracks)} hands={len(found)} events={len(events)}',flush=True)
            frame_idx+=1
    finally:
        capture.release();writer.release();hands.close()
        if args.show:cv2.destroyAllWindows()
        report={'input':str(video),'output':str(Path(args.output).resolve()),
                'processed_frames':written,'source_fps':fps,'event_count':len(events),
                'events':events,'mode':'heuristic_v3_person_tracking',
                'trained_model':False,'automatic_pass_fail':False,
                'note':'Potential alerts, not verified SIBI recognition. Same input video is not independent accuracy validation.'}
        Path(args.report).write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
        print(f'[DONE] {args.output} | report={args.report} | candidates={len(events)}',flush=True)


if __name__=='__main__':main()
