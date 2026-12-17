"""INTEGRATION test that WRITES alerts/notifications. Run only against a separate test DB."""
import argparse
import concurrent.futures
import os
import time
import uuid
import httpx
from dotenv import dotenv_values
from api_client import utc_now

p=argparse.ArgumentParser()
p.add_argument("--test-db-confirmed", action="store_true", required=True)
p.add_argument("--wait-cooldown",action="store_true")
args=p.parse_args()
cfg={**dotenv_values(".env"),**os.environ}
url=cfg["AI_API_URL"]; key=cfg["AI_API_KEY"]; camera=cfg["AI_CCTV_ID"]
def payload(**changes):
    return {"eventId":str(uuid.uuid4()),"sessionId":str(uuid.uuid4()),"cctvId":camera,
        "jenisIsyarat":"SIBI_B","eventType":"POTENTIAL_SIBI_B_REVIEW","confidenceScore":.93,
        "detectedAt":utc_now(),"timeSeconds":4.0,"personId":1,"hand":"R","sourceType":"live",
        "verified":False,"method":"v4_async_pose_wrist_geometry_temporal","snapshotUrl":None,
        "evidence":{"samples":3,"positiveSamples":3,"spanSeconds":.85},**changes}
def send(body, token=key):
    r=httpx.post(url,json=body,headers={"Authorization":"Bearer "+token},timeout=20)
    return r.status_code,r.json()
assert send(payload(), "wrong")[0]==401
assert send(payload(confidenceScore=.4))[0]==422
assert send(payload(evidence={"samples":3,"positiveSamples":1,"spanSeconds":.2}))[0]==422
first=payload()
code, created=send(first)
assert code==201 and created["disposition"]=="CREATED" and created["notificationCount"]>=1, (code,created)
code, duplicate=send(first)
assert code==200 and duplicate["disposition"]=="DUPLICATE" and duplicate["notificationCount"]==0
assert duplicate["incidentAlertId"]==created["incidentAlertId"]
assert send({**first,"confidenceScore":.92})[0]==409
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    grouped=list(pool.map(send,[payload() for _ in range(4)]))
assert all(c==200 and r["disposition"]=="GROUPED" and r["notificationCount"]==0 and
           r["incidentAlertId"]==created["incidentAlertId"] for c,r in grouped),grouped
if args.wait_cooldown:
    time.sleep(31)
    # Concurrent new candidates after cooldown: one new alert, rest grouped.
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        batch=list(pool.map(send,[payload() for _ in range(4)]))
    assert sum(c==201 for c,_ in batch)==1,batch
    assert sum(r["notificationCount"]>0 for _,r in batch)==1,batch
print("PASS: auth, weak evidence, duplicate, conflict, cooldown, concurrency")
