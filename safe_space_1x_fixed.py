"""SAFE SPACE US-19: one V4 detector, two sources (--source 0 or MP4).

Three independent parts: source reader, V4 AI worker, OpenCV view in main thread.
Video playback follows source timeline (1x target). When CPU is slow, AI drops
frames; for exhaustive validation use unchanged cctv_v4.py offline.
Candidate events require human review; never a confirmed emergency automatically.
"""
from __future__ import annotations

import argparse
import json
import math
import threading
import time
from pathlib import Path

import cv2
from torch import device
import torch

from cctv_v4 import (PersonTracker, GestureState, run_pose, wrist_rois,
                     scan_roi, update_state, EDGES)


def source_kind(s: str):
    if str(s).isdigit():
        return 'camera', int(s)
    if str(s).lower().startswith(('rtsp://','http://','https://')):
        return 'camera', s
    return 'video', s


def arguments(argv=None):
    p=argparse.ArgumentParser(description='SAFE SPACE US-19 | kamera asli / video testing, pipeline AI V4 yang sama')
    p.add_argument('--source',default='0',help='0 (kamera), 1, URL RTSP, atau path video MP4')
    p.add_argument('--show',action='store_true',help='Tampilkan jendela OpenCV (default aktif)')
    p.add_argument('--output',default='hasil_testing.mp4')
    p.add_argument('--report',default='hasil_testing.json')
    p.add_argument('--save',action='store_true',help='Simpan MP4; JSON event tetap disimpan')
    p.add_argument('--display-width',type=int,default=960)
    p.add_argument('--ai-width',type=int,default=1600,help='Resolusi input AI; 1920 lebih baik untuk tangan kecil, lebih berat')
    p.add_argument('--camera-width',type=int,default=1280)
    p.add_argument('--camera-height',type=int,default=720)
    p.add_argument('--pose-model',default='yolo11n-pose.pt')
    p.add_argument('--pose-imgsz',type=int,default=640)
    p.add_argument('--pose-confidence',type=float,default=.35)
    p.add_argument('--max-people',type=int,default=8)
    p.add_argument('--pose-every',type=int,default=2)
    p.add_argument('--roi-scale',type=float,default=1.25)
    p.add_argument('--roi-size',type=int,default=256)
    p.add_argument('--rotations',default='0,90')
    p.add_argument('--min-hand-px',type=int,default=16)
    p.add_argument('--gesture-threshold',type=float,default=.77)
    p.add_argument('--hold-seconds',type=float,default=.85)
    p.add_argument('--hold-ratio',type=float,default=.85)
    p.add_argument('--release-seconds',type=float,default=.55)
    p.add_argument('--cooldown-seconds',type=float,default=5.)
    p.add_argument('--raised-tolerance',type=float,default=.16)
    p.add_argument('--max-overlay-age',type=float,default=1.5)
    a=p.parse_args(argv)
    a.angles=[int(v.strip()) for v in a.rotations.split(',')]
    if any(v not in (0,90,180,270) for v in a.angles) or not a.angles:p.error('rotations tidak valid')
    if min(a.display_width,a.ai_width,a.roi_size)<128 or a.pose_every<1:p.error('ukuran / pose-every tidak valid')
    if a.save and source_kind(a.source)[0]=='video' and Path(a.source).resolve()==Path(a.output).resolve():
        p.error('Output tidak boleh menimpa sumber video')
    return a


class Mailbox:
    def __init__(self):
        self.lock=threading.Lock()
        self.frame=None
        self.seq=-1
        self.time_s=0.
        self.closed=False
        self.consumed=True
    def put(self,seq,t,frame):
        with self.lock:
            if not self.consumed:
                return False
            self.frame=frame
            self.seq=seq
            self.time_s=t
            self.consumed=False
            return True
    def can_accept(self):
        with self.lock:
            return self.consumed
    def take(self,last_seq):
        with self.lock:
            if self.seq==last_seq or self.frame is None:return None
            self.consumed=True
            return self.seq,self.time_s,self.frame
    def close(self):
        with self.lock:self.closed=True


class Reader:
    """Decode source independently; keep only latest preview and AI frame."""
    def __init__(self,a,kind,src,mailbox):
        self.a=a;self.kind=kind;self.src=src;self.mailbox=mailbox
        self.cap=cv2.VideoCapture(src)
        if not self.cap.isOpened():raise RuntimeError(f'Sumber gagal dibuka: {src}')
        if kind=='camera' and isinstance(src,int):
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,a.camera_width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT,a.camera_height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
        self.fps=float(self.cap.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(self.fps) or not 1<self.fps<240:self.fps=30.
        self.total=int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.lock=threading.Lock();self.preview=None;self.seq=-1;self.time_s=0.
        self.eof=False;self.error=None;self.running=True;self.start=None
        self.source_frame_count=0
        self.thread=threading.Thread(target=self.run,daemon=True)
    def start_reading(self):
        self.start=time.monotonic()
        self.thread.start()
    def run(self):
        try:
            while self.running:
                if self.kind == 'video':
                    elapsed = max(0., time.monotonic() - self.start)
                    # Source timeline defines presentation time. Drop frames that
                    # are already late before expensive decode/resize.
                    target = min(max(0, int(elapsed * self.fps)), self.total - 1) if self.total > 0 else int(elapsed*self.fps)
                    if target < self.source_frame_count:
                        remaining = self.source_frame_count / self.fps - elapsed
                        time.sleep(min(max(remaining, .001), .01))
                        continue
                    late = max(0, target - self.source_frame_count)
                    if late:
                        # cap.grab skips decode-to-NumPy and resizes for stale frames.
                        skipped = 0
                        while skipped < late and self.running:
                            if not self.cap.grab():
                                self.running=False
                                break
                            skipped += 1
                            self.source_frame_count += 1
                        if not self.running:
                            break
                ok,frame=self.cap.read()
                if not ok:
                    if self.kind=='video':break
                    time.sleep(.06)
                    continue
                seq=self.source_frame_count;self.source_frame_count+=1
                stamp=seq/self.fps if self.kind=='video' else time.monotonic()-self.start
                h,w=frame.shape[:2]
                preview_w=min(self.a.display_width,w)
                preview=cv2.resize(frame,(preview_w,max(1,round(h*preview_w/w))),interpolation=cv2.INTER_AREA)
                with self.lock:
                    self.preview=preview;self.time_s=stamp;self.seq=seq
                # Only prepare a costly separate AI image when inference worker
                # can receive one. Prevents repeatedly resizing 4K frames for nothing.
                if self.mailbox.can_accept():
                    ai_w=min(self.a.ai_width,w)
                    ai=frame if ai_w==w else cv2.resize(frame,(ai_w,max(1,round(h*ai_w/w))),interpolation=cv2.INTER_AREA)
                    self.mailbox.put(seq,stamp,ai)
        except Exception as exc:
            self.error=f'{type(exc).__name__}: {exc}'
        finally:
            self.eof=True
            self.cap.release()
    def latest(self):
        with self.lock:return self.seq,self.time_s,self.preview
    def close(self):
        self.running=False
        self.thread.join(timeout=2)


class Analysis:
    def __init__(self):
        self.lock=threading.Lock();self.ready=threading.Event()
        self.error=None;self.seq=-1;self.t=0.;self.width=1
        self.boxes=[];self.rois=[];self.hits=[];self.events=[];self.alert=None;self.count=0
        self.stop=False
    def snapshot(self):
        with self.lock:
            return (self.seq,self.t,self.width,list(self.boxes),list(self.rois),
                    list(self.hits),list(self.events),self.alert,self.count,self.error)


def ai_worker(a,mailbox,analysis):
    hands=None
    try:
        from ultralytics import YOLO
        import mediapipe as mp
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

        print(f"[GPU] YOLO menggunakan: {device}", flush=True)

        pose = YOLO(a.pose_model)
        pose.to(device)
        hands=mp.solutions.hands.Hands(static_image_mode=True,max_num_hands=2,
                    min_detection_confidence=.55,min_tracking_confidence=.45)
        tracker=PersonTracker(max_age=45)
        processed=0;last_seq=-1;events=[];last_alert=None
        analysis.ready.set()
        while not analysis.stop:
            item=mailbox.take(last_seq)
            if item is None:
                time.sleep(.01);continue
            seq,now,frame=item
            last_seq=seq
            h,w=frame.shape[:2]
            if processed%a.pose_every==0 or not tracker.tracks:
                tracker.update(run_pose(pose,frame,a.pose_imgsz,a.pose_confidence,a.max_people),processed)
            fresh=[tr for tr in tracker.tracks.values() if processed-tr.last_frame<=a.pose_every*2]
            rois=[]
            for tr in fresh:
                rois.extend(wrist_rois(tr,w,h,a.roi_scale,raise_tolerance=a.raised_tolerance))
            found=[]
            for entry in rois:
                hit=scan_roi(hands,frame,entry,a.angles,a.roi_size,a.min_hand_px,a.gesture_threshold)
                if hit is not None:found.append(hit)
            best={}
            for hit in found:
                key=(hit['person_id'],hit['side'])
                if key not in best or hit['wrist_distance']<best[key]['wrist_distance']:
                    best[key]=hit
            found=list(best.values())
            positives={key for key,hit in best.items() if hit['candidate']}
            # Same V4 temporal/geometric algorithm. Fewer analyzed frames may reduce recall.
            for tr in fresh:
                for side in ('L','R'):
                    st=tr.states.setdefault(side,GestureState())
                    if update_state(st,now,(tr.ident,side) in positives,
                            a.hold_seconds,a.hold_ratio,a.release_seconds,
                            a.cooldown_seconds,min_hits=3):
                        hit=best[(tr.ident,side)]
                        evt={'time_seconds':round(now,3),'person_id':tr.ident,
                             'hand':side,'event_type':'POTENTIAL_SIBI_B_REVIEW',
                             'score':hit['score'],'verified':False,
                             'method':'v4_async_pose_wrist_geometry_temporal'}
                        events.append(evt);last_alert=(now,tr.ident,side)
                        print(f'[KANDIDAT B] Orang {tr.ident} tangan {side} | t={now:.2f}s',flush=True)
            with analysis.lock:
                analysis.seq=seq;analysis.t=now;analysis.width=w
                analysis.boxes=[(tr.ident,tr.box.copy()) for tr in fresh]
                analysis.rois=[e[0] for e in rois]
                analysis.hits=[(hit['person_id'],hit['side'],hit['points'].copy(),hit['score'],hit['candidate']) for hit in found]
                analysis.events=list(events);analysis.alert=last_alert;analysis.count=processed+1
            processed+=1
    except Exception as exc:
        with analysis.lock:analysis.error=f'{type(exc).__name__}: {exc}'
    finally:
        analysis.ready.set()
        if hands is not None:hands.close()


def hud(frame,now,boxes,hits,events,alert,kind,is_stale,source_width):
    h,w=frame.shape[:2]
    scale=w/max(1,source_width)
    xy=lambda p:(int(p[0]*scale),int(p[1]*scale))
    if not is_stale:
        for pid,box in boxes:
            highlight=bool(alert and now-alert[0]<3 and pid==alert[1])
            color=(0,0,230) if highlight else (240,170,40)
            cv2.rectangle(frame,xy(box[:2]),xy(box[2:]),color,2 if not highlight else 4)
            x,y=xy(box[:2]);cv2.putText(frame,f'ORANG {pid}',(x,max(28,y-7)),cv2.FONT_HERSHEY_SIMPLEX,.50,color,2)
        for pid,side,points,score,candidate in hits:
            col=(40,220,40) if candidate else (0,200,255)
            for ia,ib in EDGES:cv2.line(frame,xy(points[ia]),xy(points[ib]),col,2)
            if candidate:
                px,py=xy(points[0]);cv2.putText(frame,f'B? {score:.2f}',(px+4,max(35,py-9)),
                                      cv2.FONT_HERSHEY_SIMPLEX,.52,col,2)
    panel_h=92
    cv2.rectangle(frame,(0,0),(w,panel_h),(20,27,35),-1)
    mm=int(now//60);ss=int(now%60)
    cv2.putText(frame,'SAFE SPACE | PEMANTAUAN GESTURE B',(10,27),
                cv2.FONT_HERSHEY_SIMPLEX,.62,(255,255,255),2)
    cv2.putText(frame,f'Waktu {mm:02d}:{ss:02d}   Orang {len(boxes) if not is_stale else "--"}   '
                      f'Tangan {len(hits) if not is_stale else "--"}   Kejadian {len(events)}',
                (10,56),cv2.FONT_HERSHEY_SIMPLEX,.54,(240,240,240),1)
    state='AI MEMPROSES / MENUNGGU HASIL' if is_stale else 'MONITORING AKTIF'
    cv2.putText(frame,state,(10,78),cv2.FONT_HERSHEY_SIMPLEX,.46,
                (0,190,255) if is_stale else (100,235,120),1)
    if alert and 0<=now-alert[0]<3:
        cv2.rectangle(frame,(0,panel_h),(w,panel_h+45),(0,0,175),-1)
        cv2.putText(frame,f'POTENSI HANDSIGN B - ORANG {alert[1]} TANGAN {alert[2]} - BANTUAN PERLU DI VERIFIKASI',
                    (8,panel_h+29),cv2.FONT_HERSHEY_SIMPLEX,.56,(255,255,255),2)
    return frame


def main(argv=None):
    a=arguments(argv);kind,src=source_kind(a.source)
    if kind=='video' and not Path(src).is_file():raise SystemExit(f'File tidak ada: {src}')
    mailbox=Mailbox();analysis=Analysis()
    cv2.setNumThreads(2)
    print('[START] Memuat YOLO + MediaPipe; video mulai setelah model siap...',flush=True)
    ai_thread=threading.Thread(target=ai_worker,args=(a,mailbox,analysis),daemon=True)
    ai_thread.start()
    while not analysis.ready.wait(timeout=.05):pass
    if analysis.error:raise SystemExit('Gagal memuat AI: '+analysis.error)
    print('[INFO] Video MP4: playback mengikuti waktu asli; frame terlambat dilewati agar tidak slow motion.',flush=True) if kind=='video' else None
    reader=Reader(a,kind,src,mailbox)
    reader.start_reading()
    title='SAFE SPACE US-19 | Q keluar'
    cv2.namedWindow(title,cv2.WINDOW_NORMAL)
    writer=None;drawn=0;last_seq=-1
    # Output MP4 reflects displayed frames (typically <=30 fps), not full-frame offline V4 evaluation.
    save_fps=30.
    next_save=0.
    try:
        while True:
            seq,now,preview=reader.latest()
            state=analysis.snapshot()
            if state[-1]:print('[ERROR] AI:',state[-1]);break
            if preview is not None and seq!=last_seq:
                last_seq=seq
                sseq,st,sw,boxes,rois,hits,events,alert,nai,_=state
                stale=(sseq<0 or now-st>a.max_overlay_age or (kind=='video' and st>now+.1))
                view=hud(preview.copy(),now,boxes,hits,events,alert,kind,stale,sw)
                cv2.imshow(title,view)
                drawn+=1
                if a.save and now>=next_save:
                    if writer is None:
                        hh,ww=view.shape[:2]
                        Path(a.output).parent.mkdir(parents=True,exist_ok=True)
                        writer=cv2.VideoWriter(a.output,cv2.VideoWriter_fourcc(*'mp4v'),save_fps,(ww,hh))
                        if not writer.isOpened():raise RuntimeError('Gagal membuat MP4 output')
                    writer.write(view)
                    next_save=now+1/save_fps
                if drawn%180==0:
                    print(f'[VIEW] {now:.1f}s | tampil={drawn} frame | AI={nai} frame | kandidat={len(events)}',flush=True)
            key=cv2.waitKey(1)&0xff
            if key in (ord('q'),27):break
            if reader.error:
                print('[ERROR] Reader:',reader.error);break
            if reader.eof and seq==last_seq:break
            if preview is None or seq==last_seq:time.sleep(.003)
    finally:
        reader.close();analysis.stop=True;mailbox.close()
        ai_thread.join(timeout=3)
        if writer is not None:writer.release()
        cv2.destroyAllWindows()
        _,_,_,_,_,_,events,_,nai,err=analysis.snapshot()
        Path(a.report).parent.mkdir(parents=True,exist_ok=True)
        report={'source':a.source,'source_type':kind,'mode':'v4_async_dual_source',
                'event_count':len(events),'events':events,'ai_processed_frames':nai,
                'displayed_frames':drawn,'trained_model':False,'verified_events':0,
                'note':'One V4 detector with different sources. Async processing can miss gestures; '
                       'use cctv_v4.py offline for full coverage. Saved display MP4 may have dropped frames.'}
        Path(a.report).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print(f'[SELESAI] display={drawn} frame | AI={nai} frame | kandidat={len(events)} | {a.report}',flush=True)
        if err:print('[PERINGATAN] AI error:',err)

if __name__=='__main__':main()
