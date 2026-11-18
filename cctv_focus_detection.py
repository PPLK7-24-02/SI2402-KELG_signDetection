"""US-19 CCTV: YOLO pose -> original-4K wrist crops -> MediaPipe Hands.
Does NOT train a new ML classifier; identifies heuristic B candidates for review.
"""
from __future__ import annotations
import argparse
import json
from collections import deque
from pathlib import Path
import cv2
import numpy as np

CONNECTIONS = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
               (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),
               (0,17),(17,18),(18,19),(19,20)]

def distance(a,b):return float(np.linalg.norm(np.asarray(a)-np.asarray(b)))

def is_b_candidate(pts):
    """Rough geometry heuristic; must be tuned on ground-truth CCTV examples."""
    p=np.asarray(pts, dtype=np.float32)
    palm=max(distance(p[0],p[9]), 1e-6)
    good=0
    for mcp,pip,dip,tip in [(5,6,7,8),(9,10,11,12),(13,14,15,16),(17,18,19,20)]:
        v1=p[pip]-p[mcp];v2=p[tip]-p[pip]
        straight=np.dot(v1,v2)/(np.linalg.norm(v1)*np.linalg.norm(v2)+1e-6)>.50
        extended=distance(p[tip],p[0])>distance(p[pip],p[0])*1.13
        if straight and extended: good+=1
    fingers_close=(distance(p[8],p[12])<palm*.85 and distance(p[12],p[16])<palm*.85
                  and distance(p[16],p[20])<palm*.95)
    # B in SIBI generally four aligned fingers with tucked thumb.
    thumb_tucked=distance(p[4],p[5])<palm*1.15 or distance(p[4],p[9])<palm*1.05
    return good>=4 and fingers_close and thumb_tucked

def image_points(lm, rect, rot):
    x0,y0,x1,y1=rect;w=x1-x0;h=y1-y0
    arr=np.array([(z.x,z.y) for z in lm],dtype=np.float32)
    u,v=arr[:,0],arr[:,1]
    if rot==0: ox,oy=u,v
    elif rot==90:ox,oy=v,1-u
    elif rot==180:ox,oy=1-u,1-v
    elif rot==270:ox,oy=1-v,u
    else:raise ValueError(rot)
    return np.column_stack([x0+ox*w,y0+oy*h]).astype(np.float32)

def clip_square(cx,cy,r,W,H):
    x0=max(0,int(cx-r));x1=min(W,int(cx+r));y0=max(0,int(cy-r));y1=min(H,int(cy+r))
    return (x0,y0,x1,y1) if x1-x0>24 and y1-y0>24 else None

def hand_rois(person, W,H, roi_scale=1.0, fallback=True):
    """Generate full-resolution wrist ROIs from YOLO pose; upper torso fallback."""
    box, kpts = person
    x0,y0,x1,y1=[float(z) for z in box]
    pw=max(1,x1-x0);ph=max(1,y1-y0)
    rois=[]
    for wrist_idx,elbow_idx in [(9,7),(10,8)]:
        wk=kpts[wrist_idx];ek=kpts[elbow_idx]
        if wk[2]>.22:
            cx=float(wk[0]);cy=float(wk[1]);
            if ek[2]>.22:
                cx+=.10*(wk[0]-ek[0]);cy+=.10*(wk[1]-ek[1])
            r=max(90., pw*.31, ph*.17)*roi_scale
            rect=clip_square(cx,cy,r,W,H)
            if rect:rois.append((rect,'wrist'))
    # Helps top-down CCTV where wrist keypoints are frequently occluded.
    if fallback and len(rois)<2:
        xcent=(x0+x1)*.5
        for fx,fy in [(0.22,0.24),(0.78,0.24),(0.22,0.43),(0.78,0.43)]:
            cx=x0+fx*pw;cy=y0+fy*ph
            r=max(95.,min(pw*.35,ph*.27))*roi_scale
            rect=clip_square(cx,cy,r,W,H)
            if rect:rois.append((rect,'upper-body'))
    return rois

def read_people(model, frame, imgsz, max_people):
    r=model.predict(frame, conf=.20, imgsz=imgsz, verbose=False, device='cpu')[0]
    if r.boxes is None or r.keypoints is None:return []
    boxes=r.boxes.xyxy.cpu().numpy();k=r.keypoints.data.cpu().numpy()
    persons=[]
    for b,pt in zip(boxes,k):
        if len(pt)<17:continue
        persons.append((b,pt))
    # Prioritize central, reasonably sized persons; retain other people too.
    H,W=frame.shape[:2]
    persons.sort(key=lambda p:(abs((p[0][0]+p[0][2])/2-W/2)/W+
                               abs((p[0][1]+p[0][3])/2-H/2)/H))
    return persons[:max_people]

def scan_roi(hands,frame,rect,rotations,roi_size):
    x0,y0,x1,y1=rect
    tile=frame[y0:y1,x0:x1]
    if tile.size==0:return None
    rgb=cv2.cvtColor(cv2.resize(tile,(roi_size,roi_size)),cv2.COLOR_BGR2RGB)
    rgb.flags.writeable=False
    for rot in rotations:
        if rot==0:im=rgb
        elif rot==90:im=cv2.rotate(rgb,cv2.ROTATE_90_CLOCKWISE)
        elif rot==180:im=cv2.rotate(rgb,cv2.ROTATE_180)
        else:im=cv2.rotate(rgb,cv2.ROTATE_90_COUNTERCLOCKWISE)
        res=hands.process(im)
        if not res.multi_hand_landmarks:continue
        for hand in res.multi_hand_landmarks:
            pts=image_points(hand.landmark,rect,rot)
            # A crop may detect part of face/body. Reject badly clipped landmark sets.
            if np.any(pts[:,0]<x0+2) or np.any(pts[:,0]>x1-2):continue
            if np.any(pts[:,1]<y0+2) or np.any(pts[:,1]>y1-2):continue
            return pts,is_b_candidate(pts)
    return None

def render(frame, people, rois, found, is_alert, candidates, events, sec, scale, mode):
    disp=cv2.resize(frame,(int(frame.shape[1]*scale),int(frame.shape[0]*scale)))
    def pt(x,y):return (int(x*scale),int(y*scale))
    for b,_ in people:
        cv2.rectangle(disp,pt(b[0],b[1]),pt(b[2],b[3]),(255,160,0),2)
    for rect,source in rois:
        x0,y0,x1,y1=rect
        cv2.rectangle(disp,pt(x0,y0),pt(x1,y1),(80,170,240),1)
    for points,b in found:
        for a,z in CONNECTIONS:cv2.line(disp,pt(*points[a]),pt(*points[z]),(0,200,0) if b else (100,210,255),2)
        for x,y in points:cv2.circle(disp,pt(x,y),3,(0,255,80) if b else (0,200,255),-1)
    label=f'US19 | {sec:.2f}s | PEOPLE {len(people)} | HANDS {len(found)} | B CANDIDATE {candidates} | EVENTS {events}'
    cv2.rectangle(disp,(0,0),(disp.shape[1],44),(22,22,22),-1)
    cv2.putText(disp,label,(12,30),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,255,255),2,cv2.LINE_AA)
    if is_alert:
        cv2.rectangle(disp,(0,44),(disp.shape[1],90),(0,0,180),-1)
        cv2.putText(disp,'POTENSI GESTURE B - PERLU VERIFIKASI',(15,76),cv2.FONT_HERSHEY_SIMPLEX,.9,(255,255,255),2)
    return disp

def main():
    ap=argparse.ArgumentParser(description='Auto focus people/wrists from 4K CCTV MP4')
    ap.add_argument('video')
    ap.add_argument('--output',default='hasil_testing.mp4')
    ap.add_argument('--report',default='hasil_testing.json')
    ap.add_argument('--show',action='store_true')
    ap.add_argument('--pose-model',default='yolo11n-pose.pt')
    ap.add_argument('--pose-imgsz',type=int,default=1280)
    ap.add_argument('--max-people',type=int,default=4)
    ap.add_argument('--every',type=int,default=4,help='Run expensive detection every N input frames')
    ap.add_argument('--pose-every',type=int,default=3,help='Refresh pose every N detection steps')
    ap.add_argument('--roi-scale',type=float,default=1.0)
    ap.add_argument('--roi-size',type=int,default=512)
    ap.add_argument('--rotations',default='0,90,270')
    ap.add_argument('--display-width',type=int,default=1280)
    ap.add_argument('--hold-seconds',type=float,default=.35)
    ap.add_argument('--cooldown-seconds',type=float,default=3.)
    ap.add_argument('--no-fallback-rois',action='store_true')
    ap.add_argument('--preview-rois',action='store_true',help='Draw crops on 1 frame; no model or downloads')
    args=ap.parse_args()
    path=Path(args.video)
    if not path.exists():ap.error(f'Video tidak ditemukan: {path}')
    rotations=[int(x.strip()) for x in args.rotations.split(',')]
    if not rotations or any(z not in (0,90,180,270) for z in rotations):ap.error('rotations only 0,90,180,270')
    c=cv2.VideoCapture(str(path))
    if not c.isOpened():ap.error('Video tidak dapat dibaca')
    fps=c.get(cv2.CAP_PROP_FPS) or 30
    n=int(c.get(cv2.CAP_PROP_FRAME_COUNT));W=int(c.get(3));H=int(c.get(4))
    out_w=int(args.display_width);out_h=round(out_w*H/W);scale=out_w/W
    print(f'[VIDEO] {W}x{H}, {fps:.2f}fps, {n} frames, duration ~{n/fps:.1f}s',flush=True)
    if args.preview_rois:
        # Preview a central CCTV crop without AI (checks full-resolution mapping).
        c.set(cv2.CAP_PROP_POS_MSEC,10000);ok,f=c.read()
        if not ok:raise RuntimeError('frame preview tidak ditemukan')
        example=(np.array([.35*W,.25*H,.63*W,.70*H]),np.zeros((17,3)))
        rois=hand_rois(example,W,H)
        vis=render(f,[example],rois,[],False,0,0,10.,scale,'preview')
        cv2.imwrite('preview_rois.jpg',vis)
        print('[PREVIEW] preview_rois.jpg (contoh lokasi, bukan deteksi AI)')
        return
    try:
        from ultralytics import YOLO
        import mediapipe as mp
    except ImportError as e:
        raise SystemExit(f'[DEPENDENCY] {e}. Install: python -m pip install ultralytics mediapipe==0.10.21') from e
    print('[MODEL] Loading YOLO pose (first run may download model weights)...',flush=True)
    pose=YOLO(args.pose_model)
    hands=mp.solutions.hands.Hands(static_image_mode=True,max_num_hands=2,
                                  min_detection_confidence=.40,min_tracking_confidence=.35)
    out=cv2.VideoWriter(args.output,cv2.VideoWriter_fourcc(*'mp4v'),fps,(out_w,out_h))
    if not out.isOpened():raise RuntimeError('VideoWriter gagal. Pastikan codec mp4v tersedia')
    idx=0;people=[];rois=[];found=[];events=[];b_samples=deque();last_alert=-1e6;banner_until=-1
    frame_hold=max(1,int(args.hold_seconds*fps/args.every))
    saved_frames=0
    try:
        while True:
            ok,frame=c.read()
            if not ok:break
            sec=idx/fps
            if idx%args.every==0:
                step=idx//args.every
                if step%args.pose_every==0 or not people:
                    people=read_people(pose,frame,args.pose_imgsz,args.max_people)
                rois=[]
                for p in people:
                    rois.extend(hand_rois(p,W,H,args.roi_scale,not args.no_fallback_rois))
                # Avoid redundant overlapping ROIs
                compact=[]
                for r in rois:
                    a=r[0];cx=(a[0]+a[2])/2;cy=(a[1]+a[3])/2
                    if any(
    abs(cx - (b[0][0] + b[0][2]) / 2)
    < min(a[2] - a[0], b[0][2] - b[0][0]) * 0.35
    and
    abs(cy - (b[0][1] + b[0][3]) / 2)
    < min(a[3] - a[1], b[0][3] - b[0][1]) * 0.35
    for b in compact
):continue
                    compact.append(r)
                rois=compact
                found=[]
                for rect,source in rois:
                    hit=scan_roi(hands,frame,rect,rotations,args.roi_size)
                    if hit is not None:found.append(hit)
                b_count=sum(b for _,b in found)
                b_samples.append(bool(b_count))
                while len(b_samples)>frame_hold:b_samples.popleft()
                if len(b_samples)==frame_hold and all(b_samples) and sec-last_alert>=args.cooldown_seconds:
                    last_alert=sec;banner_until=sec+1.5
                    events.append({'time_seconds':round(sec,3),'type':'POTENTIAL_B_REVIEW','source':'geometry_heuristic'})
                    print(f'[CANDIDATE] B at {sec:.2f}s (requires human verification)',flush=True)
            vis=render(frame,people,rois,found,sec<banner_until,sum(b for _,b in found),len(events),sec,scale,'heuristic')
            out.write(vis);saved_frames+=1
            if args.show:
                cv2.imshow('US-19 CCTV focus detection (Q to stop)',vis)
                if cv2.waitKey(1)&0xFF==ord('q'):break
            if idx%180==0:print(f'[PROGRESS] {idx}/{n} frames | {sec:.1f}s | people={len(people)} hands={len(found)} events={len(events)}',flush=True)
            idx+=1
    finally:
        c.release();out.release();hands.close()
        if args.show:cv2.destroyAllWindows()
    report={'video':str(path),'output':args.output,'processed_frames':saved_frames,
            'input_fps':fps,'events':events,'event_count':len(events),
            'method':'YOLO pose wrist ROI + MediaPipe + geometry heuristic',
            'model_trained':False,'limitations':'Same-video classification is not an accuracy evaluation; manual review needed.'}
    Path(args.report).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'[SELESAI] {args.output} | {args.report} | candidates={len(events)}',flush=True)

if __name__=='__main__':main()
