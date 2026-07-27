import { chromium } from 'playwright';
const b = await chromium.launch({ args: ['--use-gl=angle','--use-angle=metal','--ignore-gpu-blocklist'] });
const p = await b.newPage({ viewport: { width: 1600, height: 900 } });
await p.goto('http://localhost:4173/?capture=1',{waitUntil:'load',timeout:60000});
await p.waitForFunction(()=>window.__starfallReady===true,{timeout:45000});
await p.waitForTimeout(8000);
await p.evaluate(()=>{const w=window.__starfall.world; w.selection.length=0;
  for(let i=0;i<w.ships.count&&w.selection.length<3;i++){const s=w.ships.items[i]; if(s.alive&&s.team===0&&s.cls===1)w.selection.push(s.id);}
  window.__p0 = w.selection.map(id=>{const s=w.ship(id); return [s.pos.x,s.pos.z];});});
// right-click far from the fleet: top-left corner of the viewport
await p.mouse.move(300, 200); await p.mouse.down({button:'right'}); await p.mouse.up({button:'right'});
await p.waitForTimeout(700);
const ordered = await p.evaluate(()=>{const w=window.__starfall.world;
  return w.selection.map(id=>{const s=w.ship(id); return s.order.kind+(s.order.manual?'*':'');});});
console.log('order after far rmb :', JSON.stringify(ordered));
await p.waitForTimeout(5000);
const moved = await p.evaluate(()=>{const w=window.__starfall.world;
  return w.selection.map((id,i)=>{const s=w.ship(id); const a=window.__p0[i];
    return Math.round(Math.hypot(s.pos.x-a[0], s.pos.z-a[1]));});});
console.log('metres moved in 5s  :', JSON.stringify(moved));
// now a deliberate right-DRAG (orbit) must NOT move ships
const before = await p.evaluate(()=>{const w=window.__starfall.world; return w.selection.map(id=>{const s=w.ship(id); return [s.order.x|0,s.order.z|0];});});
await p.mouse.move(800,450); await p.mouse.down({button:'right'});
await p.mouse.move(1100,455,{steps:10}); await p.mouse.up({button:'right'});
await p.waitForTimeout(600);
const after = await p.evaluate(()=>{const w=window.__starfall.world; return w.selection.map(id=>{const s=w.ship(id); return [s.order.x|0,s.order.z|0];});});
console.log('orbit changed dest? :', JSON.stringify(before)!==JSON.stringify(after) ? 'YES (bad)' : 'no (good)');
await b.close();
