"""SAFE SPACE US-19 V4: live webcam/RTSP with V4 detection, no changes to cctv_v4.py.

Display shows the latest *analyzed* frame; AI may lag camera wall time on CPU.
All alerts are unverified candidates requiring human review.
"""
from __future__ import annotations
import argparse
import json
import math
import threading
import time
from pathlib import Path
import cv2

from cctv_v4 import (
    PersonTracker, GestureState, run_pose, wrist_rois, scan_roi,
    update_state, draw,
)


class LatestCamera:
    def __init__(self, source, width, height):
        self.cap_source = source
        self.cap = cv2.VideoCapture(source)

        if not self.cap.isOpened():
            raise RuntimeError(
                f"Tidak bisa membuka kamera: {source}"
            )

        if width:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        self.lock = threading.Lock()
        self.frame = None
        self.timestamp = 0.0
        self.seq = 0
        self.running = True

        self.thread = threading.Thread(
            target=self._read,
            daemon=True
        )
        self.thread.start()

    def _read(self):
        is_video = isinstance(self.cap_source, str) and not (
            self.cap_source.startswith(("rtsp://", "http://", "https://"))
        )

        fps = self.cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0 or not math.isfinite(fps):
            fps = 30.0

        frame_interval = 1.0 / fps
        next_frame_time = time.monotonic()

        while self.running:
            if is_video:
                wait = next_frame_time - time.monotonic()
                if wait > 0:
                    time.sleep(wait)

            ok, frame = self.cap.read()

            if not ok:
                if is_video:
                    self.running = False
                    break
                time.sleep(0.05)
                continue

            with self.lock:
                self.frame = frame
                self.timestamp = time.monotonic()
                self.seq += 1

            if is_video:
                next_frame_time = max(
                    next_frame_time + frame_interval,
                    time.monotonic()
                )

    def latest(self):
        with self.lock:
            if self.frame is None:
                return None, 0.0, self.seq
            return self.frame.copy(), self.timestamp, self.seq

    def close(self):
        self.running = False
        self.thread.join(timeout=2)
        self.cap.release()
        
def parse_args():
    p = argparse.ArgumentParser(description="SAFE SPACE V4 live camera")
    p.add_argument("--camera", default="0", help="Webcam index 0/1, or RTSP/HTTP stream URL")
    p.add_argument("--camera-width", type=int, default=1280)
    p.add_argument("--camera-height", type=int, default=720)
    p.add_argument("--pose-model", default="yolo11n-pose.pt")
    p.add_argument("--pose-imgsz", type=int, default=640)
    p.add_argument("--pose-confidence", type=float, default=.35)
    p.add_argument("--max-people", type=int, default=8)
    p.add_argument("--pose-every", type=int, default=2)
    p.add_argument("--roi-size", type=int, default=256)
    p.add_argument("--roi-scale", type=float, default=1.25)
    p.add_argument("--rotations", default="0,90")
    p.add_argument("--min-hand-px", type=int, default=16)
    p.add_argument("--gesture-threshold", type=float, default=.77)
    p.add_argument("--hold-seconds", type=float, default=.85)
    p.add_argument("--hold-ratio", type=float, default=.85)
    p.add_argument("--release-seconds", type=float, default=.55)
    p.add_argument("--cooldown-seconds", type=float, default=5.)
    p.add_argument("--raised-tolerance", type=float, default=.16)
    p.add_argument("--display-width", type=int, default=960)
    p.add_argument("--save", action="store_true", help="Simpan rekaman frame teranalisis")
    p.add_argument("--output", default="hasil_kamera.mp4")
    p.add_argument("--report", default="hasil_kamera.json")
    args=p.parse_args()
    args.angles=[int(x) for x in args.rotations.split(",")]
    if not args.angles or any(a not in (0,90,180,270) for a in args.angles):
        p.error("Rotations hanya 0,90,180,270")
    if args.pose_every<1 or args.roi_size<128 or args.display_width<320:
        p.error("Parameter pose-every/roi-size/display-width tidak valid")
    if not 0<args.hold_ratio<=1 or args.hold_seconds<=0:
        p.error("hold-ratio/hold-seconds tidak valid")
    return args


def main():
    args=parse_args()
    try:
        import mediapipe as mp
        from ultralytics import YOLO
    except ImportError as e:
        raise SystemExit("Install: python -m pip install -r requirements_v4.txt") from e
    src=int(args.camera) if args.camera.isdecimal() else args.camera
    cam=LatestCamera(src,args.camera_width,args.camera_height)
    pose=YOLO(args.pose_model)
    hands=mp.solutions.hands.Hands(
        static_image_mode=True, max_num_hands=2,
        min_detection_confidence=.55, min_tracking_confidence=.45)
    tracker=PersonTracker(max_age=120)
    events=[]
    last_overlay=(-1e9,None)
    writer=None
    processed=0
    start=time.monotonic()
    last_seq=-1
    title="SAFE SPACE US-19 V4 | KAMERA LIVE | Q untuk keluar"
    cv2.namedWindow(title,cv2.WINDOW_NORMAL)
    print("[LIVE] Kamera aktif. Q untuk berhenti. Alert adalah kandidat, bukan verifikasi.",flush=True)
    try:
        while True:
            frame, stamp, seq=cam.latest()
            if frame is None or seq==last_seq:
                if cv2.waitKey(1)&0xFF==ord("q"):break
                time.sleep(.01)
                continue
            last_seq=seq
            now=stamp-start
            h,w=frame.shape[:2]
            # Use the baseline V4 algorithms; live mode samples by processing capacity.
            if processed%args.pose_every==0 or not tracker.tracks:
                detections=run_pose(pose,frame,args.pose_imgsz,args.pose_confidence,args.max_people)
                tracker.update(detections,processed)
            fresh=[tr for tr in tracker.tracks.values() if processed-tr.last_frame<=args.pose_every*2]
            rois=[]
            for tr in fresh:
                rois.extend(wrist_rois(tr,w,h,args.roi_scale,
                                      raise_tolerance=args.raised_tolerance))
            found=[]
            for entry in rois:
                hit=scan_roi(hands,frame,entry,args.angles,args.roi_size,
                             args.min_hand_px,args.gesture_threshold)
                if hit is not None:found.append(hit)
            by_hand={}
            for hit in found:
                key=(hit["person_id"],hit["side"])
                if key not in by_hand or hit["wrist_distance"]<by_hand[key]["wrist_distance"]:
                    by_hand[key]=hit
            found=list(by_hand.values())
            positives={key for key,hit in by_hand.items() if hit["candidate"]}
            # Time-based filter uses real monotonic seconds, never fixed video timestamps.
            for tr in fresh:
                for side in ("L","R"):
                    state=tr.states.setdefault(side,GestureState())
                    if update_state(state,now,(tr.ident,side) in positives,
                                    args.hold_seconds,args.hold_ratio,
                                    args.release_seconds,args.cooldown_seconds,
                                    min_hits=3):
                        hit=by_hand[(tr.ident,side)]
                        event={
                            "time_seconds":round(now,3),"person_id":tr.ident,
                            "hand":side,"event_type":"POTENTIAL_SIBI_B_REVIEW",
                            "verified":False,"score":hit["score"],
                            "method":"v4_live_pose_wrist_landmark_geometry_temporal",
                        }
                        events.append(event)
                        last_overlay=(now,(tr.ident,side))
                        print(f"[GESTURE B?] PERSON {tr.ident} {side} "
                              f"score={hit['score']:.2f} t={now:.2f}s - PERLU VERIFIKASI",flush=True)
            alert=last_overlay[1] if now-last_overlay[0]<1.5 else None
            vis=draw(frame,tracker.tracks,rois,found,events,now,
                     alert,args.display_width,args.gesture_threshold)
            cv2.imshow(title,vis)
            if args.save:
                if writer is None:
                    Path(args.output).parent.mkdir(parents=True,exist_ok=True)
                    vh,vw=vis.shape[:2]
                    # Fixed nominal FPS; output is an analyzed-frame recording, not real-time footage.
                    writer=cv2.VideoWriter(args.output,cv2.VideoWriter_fourcc(*"mp4v"),
                                           10.0,(vw,vh))
                    if not writer.isOpened():
                        raise RuntimeError("Tidak bisa membuat file output MP4")
                writer.write(vis)
            processed+=1
            if processed%10==0:
                print(f"[PROGRESS] AI frames={processed} | people={len(fresh)} "
                      f"hands={len(found)} | candidates={len(events)}",flush=True)
            if cv2.waitKey(1)&0xFF==ord("q"):break
    except KeyboardInterrupt:
        pass
    finally:
        cam.close()
        hands.close()
        if writer is not None:writer.release()
        cv2.destroyAllWindows()
        report={
            "camera":args.camera,"mode":"v4_live_camera",
            "processed_ai_frames":processed,"event_count":len(events),
            "events":events,"trained_model":False,"verified_events":0,
            "note":"Unverified candidates only. Live CPU inference may be slower than camera FPS. "
                   "Saved MP4 contains analyzed frames at nominal 10 FPS.",
        }
        Path(args.report).parent.mkdir(parents=True,exist_ok=True)
        Path(args.report).write_text(json.dumps(report,indent=2,ensure_ascii=False),
                                    encoding="utf-8")
        print(f"[DONE] events={len(events)} | report={args.report}",flush=True)


if __name__=="__main__":
    main()
