// One browser-owned Blob read per compressed layer. Transfer the resulting
// ArrayBuffer directly to the compute worker after checking every chunk.
let model;
const checked=new Set();
onmessage=async({data})=>{
  try{
    if(data.model){
      model=data.model;
      postMessage({ready:true});
      return;
    }
    const [start,length,chunks]=data.part;
    const bank=await model.slice(start,start+length).arrayBuffer();
    if(bank.byteLength!==length)throw Error("The model is incomplete.");
    let offset=0;
    for(const [bytes,hash] of chunks){
      if(self.crypto?.subtle&&!checked.has(start+offset)){
        const digest=new Uint8Array(await crypto.subtle.digest("SHA-256",new Uint8Array(bank,offset,bytes)));
        if(Array.from(digest,b=>b.toString(16).padStart(2,"0")).join("")!==hash)
          throw Error("Model file damaged. Choose the original Nano.bin.");
        checked.add(start+offset);
      }
      offset+=bytes;
    }
    if(offset!==length)throw Error("The model is incomplete.");
    postMessage({bank},[bank]);
  }catch(e){postMessage({error:e.message||String(e)})}
};
