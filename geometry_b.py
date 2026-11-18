"""Geometric baseline for SIBI B; standalone, no webcam or MediaPipe import."""
import math


def _dist(a,b):
    return math.sqrt((a.x-b.x)**2+(a.y-b.y)**2+(a.z-b.z)**2)


def _angle(a,b,c):
    ba = (a.x-b.x,a.y-b.y,a.z-b.z)
    bc = (c.x-b.x,c.y-b.y,c.z-b.z)
    dot = sum(x*y for x,y in zip(ba,bc))
    den = math.sqrt(sum(x*x for x in ba))*math.sqrt(sum(x*x for x in bc))
    return math.degrees(math.acos(max(-1,min(1,dot/den)))) if den else 0.0


def detect_letter_b(points):
    count=0
    for mcp,pip,dip,tip in ((5,6,7,8),(9,10,11,12),(13,14,15,16),(17,18,19,20)):
        if (_angle(points[mcp],points[pip],points[dip])>145
                and _angle(points[pip],points[dip],points[tip])>145
                and _dist(points[tip],points[0])>_dist(points[pip],points[0])):
            count+=1
    if count!=4:
        return False
    palm=_dist(points[5],points[17])
    if palm<.001:
        return False
    thumb=(_dist(points[4],points[5])<palm*.8 or
           _dist(points[4],points[9])<palm*.8)
    together=all(_dist(points[a],points[b])<palm*.55
                 for a,b in ((8,12),(12,16),(16,20)))
    return thumb and together
