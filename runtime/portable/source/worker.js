let bin,engine,cross;
// Report the linear allocation and largest observed individual read buffer
// separately. The prefetch bank can be detached immediately after the copy.
let readBytes=0;
const memory=()=>({wasmBytes:engine?.memory.buffer.byteLength,readBytes});
const notify=(status,progress)=>postMessage({status,progress,...memory()});

const verified=new Set();
async function load(part,dest){
 const size=part[1]+part[3];
 await readInto(bin,part,new Uint8Array(engine.memory.buffer,dest,size),verified);
 if(storage)readBytes=Math.max(readBytes,storage.byteLength);
}
async function loadDecoder(){
 const [start,size,chunks]=assets.parts[1], hot=engine.decoder_bytes();
 let n=0,offset=0;
 while(offset<hot&&n<chunks.length)offset+=chunks[n++][0];
 if(offset!==hot||hot>=size)throw Error("Wrong decoder split.");
 cross=[start+hot,size-hot,chunks.slice(n),0];
 await load([start,hot,chunks.slice(0,n),0],engine.decoder_ptr());
}
let loader;
function request(message){
 return new Promise((resolve,reject)=>{
  loader.onmessage=({data})=>data.error?reject(Error(data.error)):resolve(data);
  loader.onmessageerror=()=>reject(Error("Layer transfer failed."));
  loader.onerror=e=>{e.preventDefault();reject(Error("Layer reader unavailable."))};
  loader.postMessage(message);
 });
}
async function prepareLoader(){
 if(!self.Worker)return;
 if(bin.studio===true||typeof bin.slice!=="function")return;
 try{
  const url=URL.createObjectURL(new Blob([readerSource],{type:"text/javascript"}));
  try{loader=new Worker(url)}finally{URL.revokeObjectURL(url)}
  await request({model:bin});
 }catch{
  loader?.terminate();loader=null;
 }
}
function prefetch(part){
 // Receive failures as values while the encoder is occupied with the prior layer.
 return loader?request({part}).catch(error=>({error})):null;
}
async function consume(part,pending){
 if(!pending){await load(part,engine.expand_ptr());return;}
 const {bank,error}=await pending;
 if(error)throw error;
 if(bank.byteLength!==part[1])throw Error("Wrong model section size.");
 readBytes=Math.max(readBytes,bank.byteLength);
 new Uint8Array(engine.memory.buffer,engine.expand_ptr()+part[3],bank.byteLength).set(new Uint8Array(bank));
 bank.transfer?.(0);
}
function text(){
 let bytes=[],s="";
 function flush(){if(bytes.length){s+=new TextDecoder().decode(Uint8Array.from(bytes));bytes=[];}}
 for(const id of new Int32Array(engine.memory.buffer,engine.output(),engine.count())){
  const t=assets.vocab[id];
  if(/^<0x[0-9a-f]{2}>$/i.test(t))bytes.push(parseInt(t.slice(3,5),16));
  else{flush();s+=t;}
 }
 flush();return s.trim();
}
onmessage=async({data})=>{
 try{
  const {parts,port,file}=data;

  if(!engine){
   notify("Preparing Pico Scribe",0);
   const bytes=code=>Uint8Array.from(atob(code),c=>c.charCodeAt(0));
   const fused=bytes(fastWasm);
   const {instance}=await WebAssembly.instantiate(WebAssembly.validate(fused)?fused:bytes(wasm));
   engine=instance.exports;engine._initialize();
  }
  if(!bin){
   bin=file;notify("Loading the decoder",0);await prepareLoader();await loadDecoder();
  }
  if(!parts.length)throw Error("That recording is too short.");
  let result=[];
  for(let j=0;j<parts.length;j+=4){
   const count=Math.min(4,parts.length-j);
   const frames=j===0?data.initial:await new Promise(resolve=>{
    port.onmessage=e=>resolve(e.data);
    port.postMessage(j);
   });
   data.initial=null;
   let next=prefetch(assets.parts[2]);
   // Front-end weights share the expansion bank and serve the whole group.
   await load(assets.parts[0],engine.front_ptr());
   for(let slot=0;slot<count;slot++)prepareFrame(frames,slot);
   for(let i=0;i<24;i++){
    notify("Listening"+(parts.length>1?" · "+(j+count)+" of "+parts.length:""),(j+count*i/26)/parts.length);
    await consume(assets.parts[i+2],next);
    if(i<23)next=prefetch(assets.parts[i+3]);
    engine.expand_block(i);
    for(let slot=0;slot<count;slot++){
     engine.select_segment(slot);engine.block(i);
    }
   }
   for(let slot=0;slot<count;slot++){
    notify("Writing transcript",(j+(count*24+slot*2)/26)/parts.length);
    engine.select_segment(slot);
    // The beam history will replace the projection tail once the keys
    // and values are ready, so reload that tail for each segment.
    await load(cross,engine.cross_ptr());
    engine.begin();
    while(!engine.step()){}
    result.push(text());
   }
  }
  port.close();
  postMessage({done:true,text:result.join(" ").trim(),...memory()});
 }catch(e){postMessage({error:e.message||String(e)})}
};

function prepareFrame(frames,slot){
 const samples=frames[slot],length=samples.length;
 new Float32Array(engine.memory.buffer,engine.wave(),length).set(samples);
 // Both callers explicitly transfer each frame's own buffer to this worker.
 // Release it before paging encoder layers, even when the group has four takes.
 frames[slot]=null;
 samples.buffer.transfer?.(0);
 if(!engine.prepare(slot,length))throw Error("Unsupported audio length.");
}

