"""Realtime-paced V4 viewer: original V4 detector functions, async latest-frame worker.
No hardcoded timestamps/person IDs. No modifications to cctv_v4.py.
"""
import argparse
import json
import math
import threading
import time
from pathlib import Path

import cv2
from cctv_v4 import (PersonTracker, GestureState, run_pose, wrist_rois,
                     scan_roi, update_state, draw)


def arguments(argv=None):
    p=argparse.ArgumentParser(description='SAFE SPACE US-19 V4 | Mode A 1x playback')
    p.add_argument('video')
    p.add_argument('--show',action='store_true',help='Show 1x live view; press Q to stop')
    p.add_argument('--output',default='hasil_testing.mp4')
    p.add_argument('--report',default='hasil_testing.json')
    p.add_argument('--pose-model',default='yolo11n-pose.pt')
    p.add_argument('--pose-imgsz',type=int,default=1280)
    p.add_argument('--pose-confidence',type=float,default=.35)
    p.add_argument('--max-people',type=int,default=8)
    p.add_argument('--roi-scale',type=float,default=1.25)
    p.add_argument('--roi-size',type=int,default=512)
    p.add_argument('--rotations',default='0,90,270')
    p.add_argument('--min-hand-px',type=int,default=22)
    p.add_argument('--gesture-threshold',type=float,default=.77)
    p.add_argument('--hold-seconds',type=float,default=.85)
    p.add_argument('--hold-ratio',type=float,default=.85)
    p.add_argument('--release-seconds',type=float,default=.55)
    p.add_argument('--cooldown-seconds',type=float,default=5.)
    p.add_argument('--raised-tolerance',type=float,default=.16)
    p.add_argument('--display-width',type=int,default=1280)
    p.add_argument('--pose-every',type=int,default=3,help='Every N AI processed frames')
    p.add_argument('--max-overlay-age',type=float,default=.45,help='Hide stale AI bounding boxes')
    a=p.parse_args(argv)
    a.angles=[int(x) for x in a.rotations.split(',')]
    if any(x not in (0,90,180,270) for x in a.angles):p.error('Invalid rotations')
    if a.pose_every<1 or a.roi_size<128 or a.display_width<320:p.error('Invalid settings')
    if not 0<a.hold_ratio<=1 or not 0<a.gesture_threshold<=1:p.error('Invalid thresholds')
    if Path(a.video).resolve()==Path(a.output).resolve():p.error('Input and output must differ')
    return a


class LatestFrame:
    """Mailbox size 1: drop old frames rather than slow down playback."""
    def __init__(self):
        self.cv=threading.Condition()
        self.item=None
        self.closed=False
    def put(self,item):
        with self.cv:
            self.item=item
            self.cv.notify()
    def take(self):
        with self.cv:
            while self.item is None and not self.closed:self.cv.wait()
            if self.closed:return None
            item=self.item
            self.item=None
            return item
    def close(self):
        with self.cv:
            self.closed=True
            self.cv.notify_all()


class Snapshot:
    def __init__(self):
        self.lock=threading.Lock()
        self.time_s=-1e9
        self.tracks={}
        self.rois=[]
        self.found=[]
        self.events=[]
        self.alert=None
        self.error=None
        self.ai_frames=0


def worker(mailbox,snapshot,a,width,height,fps):
    hands=None
    try:
        from ultralytics import YOLO
        import mediapipe as mp
        pose=YOLO(a.pose_model)
        hands=mp.solutions.hands.Hands(static_image_mode=True,max_num_hands=2,
            min_detection_confidence=.55,min_tracking_confidence=.45)
        tracker=PersonTracker(max_age=max(35,round(fps*1.5)))
        tick=0
        # V4 default temporal rule retained (min_hits=6), not relaxed to force alerts.
        while True:
            item=mailbox.take()
            if item is None:break
            idx,frame=item
            now=idx/fps
            if tick%a.pose_every==0 or not tracker.tracks:
                tracker.update(run_pose(pose,frame,a.pose_imgsz,a.pose_confidence,a.max_people),idx)
            fresh=[tr for tr in tracker.tracks.values() if idx-tr.last_frame<=round(fps*1.5)]
            rois=[]
            for tr in fresh:
                rois.extend(wrist_rois(tr,width,height,a.roi_scale,
                    raise_tolerance=a.raised_tolerance))
            found=[]
            for entry in rois:
                hit=scan_roi(hands,frame,entry,a.angles,a.roi_size,a.min_hand_px,a.gesture_threshold)
                if hit is not None:found.append(hit)
            by_hand={}
            for hit in found:
                key=(hit['person_id'],hit['side'])
                if key not in by_hand or hit['wrist_distance']<by_hand[key]['wrist_distance']:
                    by_hand[key]=hit
            found=list(by_hand.values())
            positives={key for key,hit in by_hand.items() if hit['candidate']}
            new_events=[]
            for tr in fresh:
                for side in ('L','R'):
                    state=tr.states.setdefault(side,GestureState())
                    positive=(tr.ident,side) in positives
                    if update_state(state,now,positive,a.hold_seconds,a.hold_ratio,
                                    a.release_seconds,a.cooldown_seconds,6):
                        hit=by_hand[(tr.ident,side)]
                        event={'time_seconds':round(now,3),'person_id':tr.ident,'hand':side,
                               'event_type':'POTENTIAL_SIBI_B_REVIEW','verified':False,
                               'score':hit['score'],
                               'method':'pose+raised_wrist+landmark_geometry+temporal_v4'}
                        new_events.append(event)
                        print(f"[REVIEW] person {tr.ident} {side} @ {now:.2f}s",flush=True)
            # Snapshot contains copies, never references to live mutable tracks.
            boxes={tid: type('ViewTrack',(),{'ident':tid,'box':tr.box.copy()})()
                   for tid,tr in tracker.tracks.items() if idx-tr.last_frame<=round(fps*1.5)}
            with snapshot.lock:
                snapshot.time_s=now
                snapshot.tracks=boxes
                snapshot.rois=rois
                snapshot.found=found
                if new_events:
                    snapshot.events.extend(new_events)
                    snapshot.alert=(now,(new_events[-1]['person_id'],new_events[-1]['hand']))
                snapshot.ai_frames+=1
            tick+=1
    except Exception as exc:
        with snapshot.lock:snapshot.error=f'{type(exc).__name__}: {exc}'
    finally:
        if hands is not None:hands.close()


def main(argv=None):
    a=arguments(argv)
    video=Path(a.video)
    if not video.is_file():raise SystemExit(f'Video tidak ditemukan: {video}')
    cap=cv2.VideoCapture(str(video))
    if not cap.isOpened():raise SystemExit('Tidak bisa membuka video')
    fps=cap.get(cv2.CAP_PROP_FPS) or 30.
    width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out_size=(a.display_width,round(height*a.display_width/width))
    Path(a.output).parent.mkdir(parents=True,exist_ok=True)
    writer=cv2.VideoWriter(a.output,cv2.VideoWriter_fourcc(*'mp4v'),fps,out_size)
    if not writer.isOpened():raise SystemExit('Gagal membuka MP4 output')
    mailbox=LatestFrame()
    snap=Snapshot()
    thread=threading.Thread(target=worker,args=(mailbox,snap,a,width,height,fps),daemon=True)
    thread.start()
    started=time.perf_counter()
    shown=0
    written=0
    last_frame=None
    print(f'[MODE A] Video 1x @ {fps:.2f} fps; AI async; old frames skipped for AI',flush=True)
    print('[NOTE] Output video stays 1x, but detections can lag or be missed on slow CPU.',flush=True)
    try:
        while True:
            target_idx=int((time.perf_counter()-started)*fps)
            # Read/drop frames to catch up to the video clock. Always show latest frame.
            while shown<=target_idx:
                ok,frame=cap.read()
                if not ok:break
                last_frame=frame
                mailbox.put((shown,frame.copy()))
                shown+=1
            if last_frame is None:break
            now=(shown-1)/fps
            with snap.lock:
                s_time=snap.time_s
                tracks=snap.tracks.copy()
                rois=list(snap.rois)
                found=list(snap.found)
                events=list(snap.events)
                alert=snap.alert
                error=snap.error
                ai_frames=snap.ai_frames
            if error:raise RuntimeError(error)
            if now-s_time>a.max_overlay_age:
                tracks={};rois=[];found=[]
            overlay=alert[1] if alert is not None and 0<=now-alert[0]<1.25 else None
            vis=draw(last_frame,tracks,rois,found,events,now,overlay,a.display_width,a.gesture_threshold)
            # Highlight the person linked to the alert, without altering detector.
            if overlay is not None and overlay[0] in tracks:
                box=tracks[overlay[0]].box
                scale=a.display_width/width
                cv2.rectangle(vis,(int(box[0]*scale),int(box[1]*scale)),
                              (int(box[2]*scale),int(box[3]*scale)),(0,0,255),4)
            # Fill any skipped display positions so MP4 duration stays aligned
            # with source timestamps (repeated last available visualization).
            while written<shown:
                writer.write(vis)
                written+=1
            if a.show:
                cv2.imshow('SAFE SPACE US-19 V4 | MODE A 1x | Q stop',vis)
                if cv2.waitKey(1)&0xFF==ord('q'):break
            if shown>=total and total>0:break
            if not cap.isOpened():break
            # Short sleep; video clock, not AI, controls playback.
            time.sleep(min(.005,max(0.,(shown/fps)-(time.perf_counter()-started))))
    finally:
        mailbox.close()
        thread.join(timeout=2.)
        cap.release()
        writer.release()
        if a.show:cv2.destroyAllWindows()
    with snap.lock:
        events=list(snap.events)
        ai_frames=snap.ai_frames
        error=snap.error
    report={'input':str(video),'output':str(Path(a.output).resolve()),
            'processed_frames':shown,'source_fps':fps,'event_count':len(events),
            'events':events,'mode':'v4_realtime_1x_async_latest_frame',
            'trained_model':False,'automatic_pass_fail':False,'verified_events':0,
            'ai_processed_frames':ai_frames,'ai_frame_coverage':round(ai_frames/max(1,shown),4),
            'settings':{'raised_tolerance':a.raised_tolerance,
                        'gesture_threshold':a.gesture_threshold,'hold_seconds':a.hold_seconds,
                        'hold_ratio':a.hold_ratio,'release_seconds':a.release_seconds,
                        'cooldown_seconds':a.cooldown_seconds},
            'note':'Async 1x may miss gestures. Run original cctv_v4.py for exhaustive offline baseline comparison.'}
    Path(a.report).parent.mkdir(parents=True,exist_ok=True)
    Path(a.report).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'[DONE] {a.output} | {a.report} | AI frames={ai_frames} | events={len(events)}',flush=True)
    if error:raise SystemExit(f'[ERROR] AI worker: {error}')

if __name__=='__main__':main()
