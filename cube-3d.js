/* A small canvas 3D renderer. Coordinates are physical: x right, y up, z front. */
(function(root){
  const FACE_ORDER=['U','R','F','D','L','B'];
  const NORMALS={U:[0,1,0],R:[1,0,0],F:[0,0,1],D:[0,-1,0],L:[-1,0,0],B:[0,0,-1]};
  const PALETTE={U:'#f4f4ea',R:'#df4940',F:'#43a879',D:'#f4d34d',L:'#ef9147',B:'#5084d9'};
  const CENTER_NAMES={U:'WHITE',R:'RED',F:'GREEN',D:'YELLOW',L:'ORANGE',B:'BLUE'};
  function facePosition(face,row,col){
    const a=col-1,b=1-row;
    return {U:[a,1,row-1],R:[1,b,1-col],F:[a,b,1],D:[a,-1,1-row],L:[-1,b,col-1],B:[1-col,b,-1]}[face];
  }
  function stickersFromFacelets(facelets){
    if(!/^[URFDLB]{54}$/.test(facelets))throw Error('The 3D cube needs 54 facelets.');
    return FACE_ORDER.flatMap((face,f)=>Array.from({length:9},(_,i)=>({position:facePosition(face,Math.floor(i/3),i%3),normal:[...NORMALS[face]],color:facelets[f*9+i]})));
  }
  function rotateVector(v,axis,angle){
    const c=Math.cos(angle),s=Math.sin(angle),[x,y,z]=v;
    if(axis===0)return [x,y*c-z*s,y*s+z*c];
    if(axis===1)return [x*c+z*s,y,-x*s+z*c];
    return [x*c-y*s,x*s+y*c,z];
  }
  function moveSpec(move){
    if(!/^[URFDLB](2|')?$/.test(move))throw Error('Unsupported cube move.');
    const normal=NORMALS[move[0]],axis=normal.findIndex(n=>n!==0),sign=normal[axis];
    return {axis,sign,angle:-sign*(move.endsWith("'")?-1:1)*(move.endsWith('2')?Math.PI:Math.PI/2)};
  }
  function applyMove(stickers,move){const spec=moveSpec(move);return stickers.map(s=>s.position[spec.axis]===spec.sign?{...s,position:rotateVector(s.position,spec.axis,spec.angle).map(Math.round),normal:rotateVector(s.normal,spec.axis,spec.angle).map(Math.round)}:{...s,position:[...s.position],normal:[...s.normal]});}
  function faceletsFromStickers(stickers){return FACE_ORDER.flatMap(face=>Array.from({length:9},(_,i)=>{const p=facePosition(face,Math.floor(i/3),i%3),n=NORMALS[face];const sticker=stickers.find(s=>s.position.every((x,j)=>x===p[j])&&s.normal.every((x,j)=>x===n[j]));if(!sticker)throw Error('Missing 3D sticker');return sticker.color;})).join('');}
  const add=(a,b)=>a.map((x,i)=>x+b[i]);
  const scale=(a,k)=>a.map(x=>x*k);
  const deg=n=>n*Math.PI/180;
  const easeTurn=t=>t*t*t*(10+t*(-15+6*t));
  class Animator{
    constructor(canvas,onChange=()=>{}){
      this.canvas=canvas;this.ctx=canvas.getContext('2d');this.onChange=onChange;
      this.yaw=deg(-32);this.pitch=deg(25);this.duration=1800;this.progress=0;this.playing=false;this.frame=0;
      this.source='U'.repeat(9)+'R'.repeat(9)+'F'.repeat(9)+'D'.repeat(9)+'L'.repeat(9)+'B'.repeat(9);
      this.stickers=stickersFromFacelets(this.source);
      this.observer=new ResizeObserver(()=>this.draw());this.observer.observe(canvas);
      // Keep the physical frame fixed for the entire solve: only layers rotate.
      this.draw();
    }
    cancel(){cancelAnimationFrame(this.frame);this.playing=false;this.canvas.dataset.animating='false';}
    setStep(facelets,move){this.cancel();this.rewinding=false;this.source=facelets;this.stickers=stickersFromFacelets(facelets);this.move=move||null;this.spec=move?moveSpec(move):null;this.progress=0;this.canvas.dataset.state=facelets;this.draw();this.onChange(false,0);}
    play(){if(!this.move)return;this.cancel();this.rewinding=this.progress>0;this.stickers=stickersFromFacelets(this.source);this.spec=moveSpec(this.move);this.canvas.dataset.state=this.source;this.resume();}
    pause(){this.cancel();this.onChange(false,this.progress);}
    resume(){if(!this.move||this.progress>=1&&!this.rewinding)return;this.playing=true;this.canvas.dataset.animating='true';this.lastTime=null;this.onChange(true,this.progress);this.frame=requestAnimationFrame(t=>this.tick(t));}
    tick(time){
      if(!this.playing)return;
      const delta=this.lastTime===null?0:Math.min(50,time-this.lastTime)/(this.duration*(this.move.endsWith('2')?1.5:1));this.lastTime=time;
      if(this.rewinding){this.progress=Math.max(0,this.progress-delta*1.5);if(this.progress===0){this.rewinding=false;this.onChange(true,0);}}else this.progress=Math.min(1,this.progress+delta);
      this.draw();
      if(this.progress<1||this.rewinding){this.frame=requestAnimationFrame(t=>this.tick(t));}else{this.stickers=applyMove(stickersFromFacelets(this.source),this.move);this.spec=null;this.playing=false;this.canvas.dataset.animating='false';this.canvas.dataset.state=faceletsFromStickers(this.stickers);this.draw();this.onChange(false,1);}
    }
    project(v){const view=rotateVector(rotateVector(v,1,this.yaw),0,this.pitch),factor=7/(7-view[2]);return [this.width/2+view[0]*this.unit*factor,this.height/2-view[1]*this.unit*factor,view[2]];}
    draw(){
      const rect=this.canvas.getBoundingClientRect();if(!rect.width||!rect.height)return;
      this.width=rect.width;this.height=rect.height;this.unit=Math.min(this.width,this.height)*.166;
      const dpr=Math.min(devicePixelRatio||1,2),w=Math.round(this.width*dpr),h=Math.round(this.height*dpr);
      if(this.canvas.width!==w||this.canvas.height!==h){this.canvas.width=w;this.canvas.height=h;}
      const ctx=this.ctx;ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,this.width,this.height);
      const glow=ctx.createRadialGradient(this.width*.5,this.height*.5,15,this.width*.5,this.height*.5,this.width*.52);glow.addColorStop(0,'#162541');glow.addColorStop(1,'#080e2000');ctx.fillStyle=glow;ctx.fillRect(0,0,this.width,this.height);
      const polygons=[],spec=this.spec,ease=easeTurn(this.progress);
      const transformed=(v,active)=>spec&&active?rotateVector(v,spec.axis,spec.angle*ease):v;
      const makeFace=(position,normal,half,offset,color,active,label)=>{
        const n=transformed(normal,active),viewNormal=rotateVector(rotateVector(n,1,this.yaw),0,this.pitch);if(viewNormal[2]<=.015)return;
        const axis=normal.findIndex(x=>x!==0),axes=[0,1,2].filter(x=>x!==axis),center=add(scale(position,1.04),scale(normal,offset));
        const points=[[-1,-1],[1,-1],[1,1],[-1,1]].map(([a,b])=>{const v=[...center];v[axes[0]]+=a*half;v[axes[1]]+=b*half;return this.project(transformed(v,active));});
        polygons.push({points,depth:points.reduce((s,p)=>s+p[2],0)/4,color,active,label,center:this.project(transformed(center,active))});
      };
      for(let x=-1;x<=1;x++)for(let y=-1;y<=1;y++)for(let z=-1;z<=1;z++){const p=[x,y,z],active=!!spec&&p[spec.axis]===spec.sign;for(const n of Object.values(NORMALS))makeFace(p,n,.495,.495,'#10151f',active);}
      for(const s of this.stickers){const active=!!spec&&s.position[spec.axis]===spec.sign;const face=FACE_ORDER.find(f=>NORMALS[f].every((v,i)=>v===s.normal[i]));const isCenter=s.position.filter(v=>v!==0).length===1;makeFace(s.position,s.normal,.422,.501,PALETTE[s.color],active,isCenter?face:null);}
      polygons.sort((a,b)=>a.depth-b.depth);
      for(const poly of polygons){ctx.beginPath();poly.points.forEach((p,i)=>i?ctx.lineTo(p[0],p[1]):ctx.moveTo(p[0],p[1]));ctx.closePath();ctx.fillStyle=poly.color;ctx.fill();ctx.lineWidth=poly.active?1.5:1;ctx.strokeStyle=poly.active?'#64e7edaa':'#080e20';ctx.stroke();if(poly.label){const name=CENTER_NAMES[poly.label],size=Math.max(8,this.unit*.15);ctx.font=`700 ${size}px system-ui`;const width=Math.max(25,ctx.measureText(name).width+8),height=size*2.8;ctx.fillStyle='#080e20ee';ctx.fillRect(poly.center[0]-width/2,poly.center[1]-height/2,width,height);ctx.fillStyle='#ffffff';ctx.textAlign='center';ctx.textBaseline='middle';ctx.font=`700 ${size*1.3}px system-ui`;ctx.fillText(poly.label,poly.center[0],poly.center[1]-size*.58);ctx.font=`700 ${size}px system-ui`;ctx.fillText(name,poly.center[0],poly.center[1]+size*.75);}}
      this.canvas.dataset.progress=String(this.progress);
    }
    destroy(){this.cancel();this.observer.disconnect();}
  }
  root.Cube3D={stickersFromFacelets,faceletsFromStickers,rotateVector,moveSpec,applyMove,Animator};
  if(typeof module!=='undefined')module.exports=root.Cube3D;
})(globalThis);
