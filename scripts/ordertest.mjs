import { chromium } from 'playwright';
const b = await chromium.launch({ args: ['--use-gl=angle','--use-angle=metal','--ignore-gpu-blocklist'] });
const p = await b.newPage({ viewport: { width: 1600, height: 900 } });
const errs=[]; p.on('pageerror',e=>errs.push(e.message));
await p.goto('http://localhost:4173/?capture=1&scenario=battle',{waitUntil:'load',timeout:60000});
await p.waitForFunction(()=>window.__starfallReady===true,{timeout:45000});
await p.waitForTimeout(9000);
// select a player ship via API, then right-click empty space
await p.evaluate(()=>{const w=window.__starfall.world; w.selection.length=0;
  for(let i=0;i<w.ships.count&&w.selection.length<4;i++){const s=w.ships.items[i]; if(s.alive&&s.team===0&&s.cls===1)w.selection.push(s.id);} });
const before = await p.evaluate(()=>{const w=window.__starfall.world; return w.selection.map(id=>{const s=w.ship(id); return s.order.kind+(s.order.manual?'*':'');});});
console.log('before rmb  ', JSON.stringify(before), 'sel', before.length);
await p.mouse.click(1150, 300, { button: 'right' });
await p.waitForTimeout(900);
const after = await p.evaluate(()=>{const w=window.__starfall.world; return w.selection.map(id=>{const s=w.ship(id); return s.order.kind+(s.order.manual?'*':'');});});
console.log('after rmb   ', JSON.stringify(after));
// second right click elsewhere
await p.mouse.click(700, 620, { button: 'right' });
await p.waitForTimeout(900);
const after2 = await p.evaluate(()=>{const w=window.__starfall.world; return w.selection.map(id=>{const s=w.ship(id); const o=s.order; return o.kind+(o.manual?'*':'')+'@'+[o.x|0,o.z|0];});});
console.log('after 2nd   ', JSON.stringify(after2));
console.log('selection kept:', (await p.evaluate(()=>window.__starfall.world.selection.length)));
if(errs.length){console.log('errors:',errs.slice(0,3));}
await b.close();
