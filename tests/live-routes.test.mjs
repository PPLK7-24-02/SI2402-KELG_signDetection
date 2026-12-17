import test from "node:test";
import assert from "node:assert/strict";
import { mkdtemp, writeFile, utimes, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { registerHooks } from "node:module";

const root = await mkdtemp(join(tmpdir(), "safe-space-live-"));
process.env.CCTV_LIVE_DIR = root;
const base = new URL("../website/app/", import.meta.url);
const source = new URL("satgas-ppks/us-06/live-source.ts", base).href;

// Only database and authenticated-session boundaries are mocked; the actual
// API handlers and filesystem implementation run against a temp directory.
globalThis.__liveTest = {
  role: "SATGAS",
  cameras: [
    {idCCTV: "cam-1", kodeKamera: "CAM-1", posisi: "Koridor", isAktif: true, lokasi: {namaGedung: "A", area: "Lantai 1"}, streamUrl: "secret-config"},
    {idCCTV: "cam-2", kodeKamera: "CAM-2", posisi: "Lobby", isAktif: true, lokasi: {namaGedung: "B", area: "Lantai 1"}},
    {idCCTV: "cam-off", kodeKamera: "CAM-OFF", posisi: "Lobby", isAktif: false, lokasi: {namaGedung: "B", area: "Lantai 1"}},
  ],
};
const asData = s => "data:text/javascript," + encodeURIComponent(s);
const prismaStub = asData(`export default {cCTV:{
 findMany: async ({select}) => globalThis.__liveTest.cameras.map(row=>Object.fromEntries(Object.keys(select).map(key=>[key,row[key]]))),
 findUnique: async ({where}) => globalThis.__liveTest.cameras.find(row=>row.idCCTV===where.idCCTV) ?? null
}}`);
const authStub = asData(`export class CctvError extends Error { constructor(status,message){super(message);this.status=status} }
export async function requireSatgas(){ const role=globalThis.__liveTest.role; if(role!=="SATGAS") throw new CctvError(role===null?401:403,"denied") }
export async function withSatgas(handler){try{await requireSatgas();return Response.json({success:true,data:await handler()},{headers:{"Cache-Control":"private, no-store"}})}catch(e){return Response.json({success:false},{status:e.status??500})}}`);
const hooks = registerHooks({resolve(specifier, context, nextResolve){
  if(specifier==="@/lib/prisma") return {url:prismaStub,shortCircuit:true};
  if(specifier==="@/app/satgas-ppks/us-06/server") return {url:authStub,shortCircuit:true};
  if(specifier==="@/app/satgas-ppks/us-06/live-source") return {url:source,shortCircuit:true};
  return nextResolve(specifier,context);
}});
const list = await import(new URL("api/satgas-ppks/monitoring-cctv/kamera/route.ts",base));
const live = await import(new URL("api/satgas-ppks/monitoring-cctv/live/route.ts",base));
const req = id => new Request("http://localhost/api/satgas-ppks/monitoring-cctv/live?"+new URLSearchParams({cctvId:id}));
const fakeJpeg=Uint8Array.from([255,216,1,2,255,217]);

test("authenticated Satgas lists all cameras without a report; only fresh enabled camera LIVE", async () => {
  await writeFile(join(root,"cam-1.jpg"), fakeJpeg);
  await writeFile(join(root,"cam-off.jpg"), fakeJpeg);
  const response = await list.GET();
  const {data:{cameras}} = await response.json();
  assert.equal(response.status,200);
  assert.deepEqual(cameras.map(x=>x.status),["LIVE","OFFLINE","NONAKTIF"]);
  assert.ok(cameras.every(x=>!("streamUrl" in x)));
});
test("live returns JPEG with no-store without laporanId", async () => {
  await writeFile(join(root,"cam-1.jpg"), fakeJpeg);
  const response=await live.GET(req("cam-1"));
  assert.equal(response.status,200);
  assert.equal(response.headers.get("Content-Type"),"image/jpeg");
  assert.match(response.headers.get("Cache-Control"),/no-store/);
  assert.deepEqual(new Uint8Array(await response.arrayBuffer()),fakeJpeg);
});
test("stale, missing, disabled and traversal cameras are not exposed",async()=>{
  const old=new Date(Date.now()-10000);
  await utimes(join(root,"cam-1.jpg"),old,old);
  assert.equal((await live.GET(req("cam-1"))).status,503);
  assert.equal((await live.GET(req("cam-2"))).status,503);
  assert.equal((await live.GET(req("cam-off"))).status,403);
  assert.equal((await live.GET(req("../cam-1"))).status,400);
  assert.equal((await live.GET(req("unknown"))).status,404);
});
test("malformed and oversized frames are refused", async()=>{
  await writeFile(join(root,"cam-1.jpg"),"not a jpeg");
  assert.equal((await live.GET(req("cam-1"))).status,503);
  await writeFile(join(root,"cam-1.jpg"),new Uint8Array(3*1024*1024+1));
  assert.equal((await live.GET(req("cam-1"))).status,503);
});
test("both new endpoints require Satgas",async()=>{
  for(const [role,status] of [[null,401],["PELAPOR",403]]){
    globalThis.__liveTest.role=role;
    assert.equal((await list.GET()).status,status);
    assert.equal((await live.GET(req("cam-1"))).status,status);
  }
  globalThis.__liveTest.role="SATGAS";
});
test.after(async()=>{hooks.deregister();await rm(root,{recursive:true,force:true})});
