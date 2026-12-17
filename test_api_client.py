import json
import sqlite3
import tempfile
import time
import unittest
from pathlib import Path

import httpx
from api_client import ApiClient, build_payload

EVENT = {"event_type":"POTENTIAL_SIBI_B_REVIEW","score":0.93,"time_seconds":11.2,
         "person_id":8,"hand":"R","method":"v4_async_pose_wrist_geometry_temporal"}
SAMPLES = [(0., True), (.4, True), (.85, True)]
SESSION = "d58d118e-c30d-4eb2-81e5-cfd5c9b26511"

class TestApi(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.db = Path(self.temp.name)/"outbox.sqlite3"
        self.calls = []
    def tearDown(self):
        self.temp.cleanup()
    def make(self, handler):
        return ApiClient("http://localhost:3000/api/ai/detections","a"*64,"cctv-001",self.db,
                         httpx.MockTransport(handler))
    def test_payload(self):
        p = build_payload(EVENT,SAMPLES,"cctv-001",SESSION)
        self.assertEqual(p["evidence"],{"samples":3,"positiveSamples":3,"spanSeconds":.85})
        self.assertFalse(p["verified"])
        self.assertIsNone(p["snapshotUrl"])
    def test_timeout_retry_same_id_restart(self):
        def timeout(req):
            self.calls.append(json.loads(req.content))
            raise httpx.ReadTimeout("mock timeout")
        a=self.make(timeout)
        a.queue.put(build_payload(EVENT,SAMPLES,"cctv-001",SESSION))
        conn=a._connect()
        a._persist(conn)
        with httpx.Client(transport=a.transport) as http:
            a._deliver(conn,http)
        attempts,state=conn.execute("SELECT attempts,state FROM outbox").fetchone()
        self.assertEqual((attempts,state),(1,"pending"))
        conn.execute("UPDATE outbox SET next_attempt=0");conn.commit();conn.close()
        def ack(req):
            p=json.loads(req.content);self.calls.append(p)
            return httpx.Response(200,json={"ok":True,"eventId":p["eventId"],"disposition":"DUPLICATE"})
        b=self.make(ack)
        conn=b._connect()
        with httpx.Client(transport=b.transport) as http: b._deliver(conn,http)
        self.assertEqual(self.calls[0],self.calls[1])
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM outbox").fetchone()[0],0)
        conn.close()
    def test_rate_limit_retries(self):
        a=self.make(lambda req:httpx.Response(429,headers={"Retry-After":"10"}))
        a.queue.put(build_payload(EVENT,SAMPLES,"cctv-001",SESSION))
        conn=a._connect();a._persist(conn)
        with httpx.Client(transport=a.transport) as http: a._deliver(conn,http)
        state,next_try=conn.execute("SELECT state,next_attempt FROM outbox").fetchone()
        self.assertEqual(state,"pending")
        self.assertGreater(next_try,time.time()+9)
        conn.close()
    def test_terminal_error_dead_letter(self):
        a=self.make(lambda req:httpx.Response(422,json={"ok":False}))
        a.queue.put(build_payload(EVENT,SAMPLES,"cctv-001",SESSION))
        conn=a._connect();a._persist(conn)
        with httpx.Client(transport=a.transport) as http: a._deliver(conn,http)
        self.assertEqual(conn.execute("SELECT state FROM outbox").fetchone()[0],"dead")
        conn.close()
    def test_reject_insecure_url(self):
        with self.assertRaises(ValueError):
            ApiClient("http://remote.example/api/ai/detections","a"*64,"cctv-001",self.db)

if __name__ == "__main__":
    unittest.main()
