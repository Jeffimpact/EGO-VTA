import { mkdirSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

function designRig() {
  // Each cell is either solid or empty. Common cell faces cancel before deformation.
  // Mapping whole grid planes keeps the mating edges identical on angled surfaces.
  const parts = {};
  function make(name, bodies, cuts, deform = p => p) {
    const solids = [...bodies, ...cuts];
    const grid = [0, 1, 2].map(a => [...new Set(solids.flatMap(b => [b[a], b[a + 3]]))].sort((a,b) => a-b));
    const occupied = new Set();
    const inside = (p, b) => p.every((v, a) => b[a] < v && v < b[a + 3]);
    const cells = grid.map(a => a.slice(1).map((v, i) => (v + a[i]) / 2));
    for (const [i, x] of cells[0].entries()) for (const [j, y] of cells[1].entries()) for (const [k, z] of cells[2].entries()) {
      const m = [x, y, z];
      if (bodies.some(b => inside(m, b)) && !cuts.some(b => inside(m, b))) occupied.add([i,j,k].join());
    }
    const triangles = [];
    const layout = [[0,1,2],[1,2,0],[2,0,1]];
    for (const cell of occupied) {
      const index = cell.split(',').map(Number);
      for (const [axis, a, b] of layout) for (const dir of [-1,1]) {
        const neighbor = [...index]; neighbor[axis] += dir;
        if (occupied.has(neighbor.join())) continue;
        const quad = [[0,0],[1,0],[1,1],[0,1]].map(([s,t]) => {
          const v = [...index];
          v[axis] += dir > 0 ? 1 : 0; v[a] += s; v[b] += t;
          return deform(v.map((value, n) => grid[n][value])).map(w => Number(w.toFixed(5)));
        });
        if (dir < 0) quad.reverse();
        triangles.push([quad[0],quad[1],quad[2]], [quad[0],quad[2],quad[3]]);
      }
    }
    parts[name] = triangles;
  }
  const depth = (x, y, w, h) => [x-w/2,y-h/2,-1,x+w/2,y+h/2,40];
  const slope = deg => Math.tan(deg * Math.PI / 180);

  // The coupon repeats actual strap and tie aperture sizes in the flat orientation.
  make('01-fit-coupon', [[-19,-15,0,19,15,3.2]], [
    depth(-12,0,3.2,21), depth(-4,0,3.8,21), depth(5,0,2.4,4), depth(12,0,2.8,5)
  ]);

  // On the head, +Y points up the forehead and +Z points out toward the scene.
  // The camera deck slopes out at the top. Its outward normal therefore points down.
  const headBase = [-46,-19,0,46,19,3.2];
  const headDeck = [-37,-17,3.2,37,17,4.2];
  const headCuts = [depth(-41.5,0,3.8,21),depth(41.5,0,3.8,21)];
  for (const x of [-28,-8]) for (const y of [-13,13]) headCuts.push(depth(x,y,5,2.8));
  for (const x of [12,25]) for (const y of [-11,11]) headCuts.push(depth(x,y,5,2.8));
  make('02-head-camera-imu-25deg', [headBase, headDeck], headCuts, ([x,y,z]) =>
    [x,y,z <= 3.2 ? z : 3.2 + (z-3.2)*(2.4 + (y+17)*slope(25))]);

  // On the wrist, +Y points toward the fingertips, +Z away from the back of the hand.
  // Leaning the top toward the fingertips aims the camera below the dorsal plane.
  const wristBase = [-27,-21,0,27,21,3.2];
  const wristDeck = [-21,-6,3.2,21,-2,38];
  const wristCuts = [depth(-22,1,3.8,21),depth(22,1,3.8,21)];
  for (const x of [-10,10]) for (const z of [9,33]) wristCuts.push([x-2.5,-25,z-1.4,x+2.5,25,z+1.4]);
  make('03-wrist-camera-15deg', [wristBase,wristDeck], wristCuts,
    ([x,y,z]) => [x,y+Math.max(0,z-3.2)*slope(15),z]);

  // Flat reference backing. Place the sensor on an insulating sheet and use a soft actuator.
  // The open end routes the sensor tail straight out. The 18.5 mm clear width is provisional.
  make('04-fsr-bench-carrier', [
    [-23,-14,0,23,14,3.2], [-12,-12,3.2,-9.25,8,4.7],
    [9.25,-12,3.2,12,8,4.7], [-12,8,3.2,12,11,4.7]
  ],[depth(-18,0,3.8,21),depth(18,0,3.8,21)]);
  return parts;
}

function writeStl(name, triangles) {
  const lines = ['solid '+name];
  for (const [a,b,c] of triangles) {
    const u = b.map((v,i) => v-a[i]), v = c.map((w,i) => w-a[i]);
    const n = [u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]];
    const length = Math.hypot(...n);
    if (length < 1e-9) throw new Error('Degenerate triangle in '+name);
    lines.push('facet normal '+n.map(w=>Number((w/length).toFixed(7))).join(' '),'outer loop',
      ...[a,b,c].map(p=>'vertex '+p.join(' ')),'endloop','endfacet');
  }
  return lines.concat('endsolid '+name,'').join('\n');
}

function inspectMesh(stl) {
  const verts = [...stl.matchAll(/^vertex (.*)$/gm)].map(m=>m[1].split(' ').map(Number));
  const faces = [], edges = new Map();
  const bounds = [0,1,2].map(k => [Math.min(...verts.map(p=>p[k])), Math.max(...verts.map(p=>p[k]))]);
  let volume = 0;
  for (let t=0;t<verts.length;t+=3) {
    const face = verts.slice(t,t+3); faces.push(face);
    const [a,b,c] = face;
    volume += (a[0]*(b[1]*c[2]-b[2]*c[1]) + a[1]*(b[2]*c[0]-b[0]*c[2]) + a[2]*(b[0]*c[1]-b[1]*c[0]))/6;
    for (let i=0;i<3;i++) {
      const p=face[i].join(),q=face[(i+1)%3].join(), id=[p,q].sort().join('|');
      if (!edges.has(id)) edges.set(id,[]);
      edges.get(id).push([t/3,p<q?1:-1]);
    }
  }
  const adjacent = faces.map(()=>[]);
  for (const pair of edges.values()) {
    if (pair.length !== 2 || pair[0][1]+pair[1][1] !== 0) throw Error('Open or inconsistent edge');
    const [[a],[b]]=pair; adjacent[a].push(b); adjacent[b].push(a);
  }
  const seen=new Set([0]), queue=[0];
  while(queue.length) for(const n of adjacent[queue.pop()]) if(!seen.has(n)) {seen.add(n);queue.push(n);}
  if(seen.size!==faces.length || volume<=0 || bounds[2][0]!==0) throw Error('Disconnected, inverted or off bed');
  // At each probe height, every segment endpoint must meet one other segment.
  // Offset probes from grid boundaries to avoid coplanar triangles.
  let layers=0;
  for(let z=0.0973;z<bounds[2][1];z+=0.2) {
    const hits=new Map();
    for(const face of faces) for(let i=0;i<3;i++) {
      const ordered=[face[i],face[(i+1)%3]].sort((p,q)=>p[2]-q[2]);
      const [a,b]=ordered;
      if ((a[2]<z)===(b[2]<z)) continue;
      const t=(z-a[2])/(b[2]-a[2]);
      const key=[0,1].map(k=>Math.round((a[k]+t*(b[k]-a[k]))*1e6)).join();
      hits.set(key,(hits.get(key)||0)+1);
    }
    if(!hits.size || [...hits.values()].some(n=>n!==2)) throw Error('Open layer at '+z);
    layers++;
  }
  return {triangles:faces.length,dimensions_mm:bounds.map(([a,b])=>Number((b-a).toFixed(2))),mesh_volume_cm3:Number((volume/1000).toFixed(2)),closed_probe_layers:layers};
}

const directory = dirname(fileURLToPath(import.meta.url));
const printDirectory = join(directory, 'print');
mkdirSync(printDirectory, { recursive: true });
const report = {};
for (const [name, triangles] of Object.entries(designRig())) {
  const stl = writeStl(name, triangles);
  report[name] = inspectMesh(stl);
  writeFileSync(join(printDirectory, name + '.stl'), stl);
}
writeFileSync(join(directory, 'mesh-report.json'), JSON.stringify(report, null, 2) + '\n');
