// Consume each JPEG as it arrives, without waiting for the rest of the batch.
export async function readImages(response, decode, accept) {
  const reader=response.body.getReader();
  let chunk=new Uint8Array(), offset=0;
  async function read(size) {
    const out=new Uint8Array(size); let written=0;
    while (written<size) {
      if (offset===chunk.length) {
        const part=await reader.read();
        if (part.done) throw new Error('取帧响应不完整，请重新加载回合');
        chunk=part.value;offset=0;
      }
      const count=Math.min(size-written,chunk.length-offset);
      out.set(chunk.subarray(offset,offset+count),written);written+=count;offset+=count;
    }
    return out;
  }
  try {
    const length=new DataView((await read(4)).buffer).getUint32(0);
    if (length>65536) throw new Error('取帧响应头无效');
    const header=JSON.parse(new TextDecoder().decode(await read(length)));
    if (!Array.isArray(header.indices) || !Array.isArray(header.lengths) ||
        header.indices.length>16 || header.indices.length!==header.lengths.length) throw new Error('取帧列表无效');
    for (let i=0;i<header.indices.length;i++) {
      const size=header.lengths[i];
      if (!Number.isInteger(size) || size<1 || size>32*1024**2) throw new Error('取帧大小无效');
      const image=await decode(new Blob([await read(size)],{type:'image/jpeg'}));
      accept(header.indices[i],image);
    }
  } finally {
    await reader.cancel().catch(()=>{});
    reader.releaseLock();
  }
}
