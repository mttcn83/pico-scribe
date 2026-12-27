// Keep a single input buffer for the lifetime of this worker. The stream
// may return short reads or detach its input, so follow the returned view.
let storage;
// Loopback studio only. One HTTP range per layer, reassembled into the same
// verified, 1 MiB chunks used for local File objects. Neither worker ever
// downloads or caches a Blob for the entire model.
function studioSource(at,length){
 const end=at+length-1;
 const url=new URL("/portable/Nano.bin",self.location.origin);
 const response=fetch(url,{headers:{Range:"bytes="+at+"-"+end},mode:"same-origin",
   credentials:"omit",cache:"no-store",redirect:"error"});
 let reader,rest,received=0;
 return async bytes=>{
  if(!reader){
   const r=await response;
   if(r.status!==206 || !r.body ||
      !r.headers.get("Content-Range")?.startsWith("bytes "+at+"-"+end+"/") ||
      Number(r.headers.get("Content-Length"))!==length){
    await r.body?.cancel();
    throw Error("Could not read this section of the local model.");
   }
   reader=r.body.getReader();
  }
  if(!storage||storage.byteLength<bytes)storage=new ArrayBuffer(1048576);
  const data=new Uint8Array(storage,0,bytes);
  for(let pos=0;pos<bytes;){
   if(!rest?.length){
    const {value,done}=await reader.read();
    if(done||!value?.length)throw Error("The local model stream was interrupted.");
    rest=value;
   }
   const n=Math.min(bytes-pos,rest.length);
   data.set(rest.subarray(0,n),pos);
   rest=rest.subarray(n);
   pos+=n;
  }
  received+=bytes;
  if(received===length){
   reader.releaseLock();
   rest=null;
  }
  return data;
 };
}
function source(file,at,length){
 if(file.studio===true)return studioSource(at,length);
 let reader,position=at;
 try{reader=file.slice(at,at+length).stream().getReader({mode:"byob"})}catch{}
 async function direct(bytes){
  const value=await file.slice(position,position+bytes).arrayBuffer();
  if(value.byteLength!==bytes)throw Error("The model is incomplete.");
  position+=bytes;
  return new Uint8Array(value);
 }
 return async bytes=>{
  if(!reader)return direct(bytes);
  if(!storage||storage.byteLength<bytes)storage=new ArrayBuffer(1048576);
  let n=0;
  // On a stalled file stream, abandon that reader and retry the whole
  // uncommitted chunk through Blob.slice. Verification still follows.
  const pending=reader;
  const deadline=setTimeout(()=>pending.cancel().catch(()=>{}),8000);
  try{
   while(n<bytes){
    const {value,done}=await pending.read(new Uint8Array(storage,n,bytes-n),{min:bytes-n});
    if(done||!value?.length)throw Error("Interrupted model stream.");
    storage=value.buffer;
    n+=value.byteLength;
   }
  }catch{
   pending.cancel().catch(()=>{});
   reader=null;
   storage=null;
   return direct(bytes);
  }finally{clearTimeout(deadline)}
  position+=n;
  if(position===at+length){
   pending.cancel().catch(()=>{});
   pending.releaseLock();
  }
  return new Uint8Array(storage,0,bytes);
 }
}

// A selected File is an immutable snapshot. Check each piece on first use.
// Never pass a WebAssembly buffer to a BYOB reader, which detaches inputs.
async function readInto(file,part,dst,verified){
 const [start,length,chunks,pad]=part;
 // Mixed bit depths use a shared buffer with end-aligned sections.
 if(pad)dst=dst.subarray(pad);
 if(dst.byteLength!==length)throw Error("Wrong model section size.");
 const read=source(file,start,length);
 let offset=0;
 for(const [bytes,hash] of chunks){
  const data=await read(bytes);
  if(data.byteLength!==bytes)throw Error("The model is incomplete.");
  // The loopback server can change between requests, unlike a File snapshot.
  if(self.crypto?.subtle&&(file.studio===true||!verified.has(start+offset))){
   const digest=new Uint8Array(await crypto.subtle.digest("SHA-256",data));
   if(Array.from(digest,b=>b.toString(16).padStart(2,"0")).join("")!==hash)
    throw Error("Model file damaged. Choose the original Nano.bin.");
   verified.add(start+offset);
  }
  dst.set(data,offset);
  offset+=bytes;
 }
 if(offset!==length)throw Error("The model is incomplete.");
}
