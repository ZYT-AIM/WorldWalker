// Bounded look-ahead; one pose can serve many text-only presentation frames.
export class FrameBuffer {
  constructor(plan, fetchImage, changed, fetchImages = null, maxBytes = 1024**3) {
    this.fetchImages = fetchImages; this.requests = new Set();
    this.plan = plan; this.fetchImage = fetchImage; this.changed = changed;
    this.cache = new Map(); this.inflight = new Map(); this.failed = new Map();
    this.cursor = 0; this.closed = false;
    this.setBudget(maxBytes, false);
  }
  setBudget(bytes, pump = true) {
    this.maxBytes = bytes;
    this.frameBytes = (this.plan.camera?.width || 640)*(this.plan.camera?.height || 480)*4;
    this.capacity = Math.max(1,Math.floor(bytes/this.frameBytes));
    this.ahead = Math.max(1,this.capacity-Math.min(32,Math.floor(this.capacity/10)));
    if (pump) this.pump();
  }
  seek(frame) { this.cursor = frame; this.pump(); }
  wanted() {
    const ids = new Set();
    for (let i = this.cursor; i < this.plan.frames.length; i++) {
      ids.add(this.plan.frames[i]);
      if (ids.size >= this.ahead) break;
    }
    return ids;
  }
  pump() {
    if (this.closed) return;
    const wanted = this.wanted();
    for (const [id, image] of this.cache) {
      if (this.cache.size <= this.capacity) break;
      if (!wanted.has(id)) { image.close?.(); this.cache.delete(id); }
    }
    const missing = [...wanted].filter(id => !this.cache.has(id) && !this.inflight.has(id) && !this.failed.has(id));
    while (missing.length && this.requests.size < 2) {
      // Fetch the current frame immediately; amortize network RTT for look-ahead.
      const count = this.fetchImages && missing[0] !== this.plan.frames[this.cursor] ? 16 : 1;
      const ids = missing.splice(0,count);
      const controller = new AbortController(); this.requests.add(controller);
      for (const id of ids) this.inflight.set(id,controller);
      const accept = (id, image) => {
        if (this.closed || !ids.includes(id)) { image.close?.(); return; }
        this.cache.set(id,image);
        this.changed();
      };
      const pending = ids.length === 1
        ? this.fetchImage(ids[0],controller.signal).then(image => new Map([[ids[0],image]]))
        : this.fetchImages(ids,controller.signal,accept);
      pending.then(images => {
        for (const [id,image] of images) {
          if (this.closed) image.close?.();
          else this.cache.set(id,image);
        }
      }).catch(error => {
        if (!this.closed && error.name !== 'AbortError') for (const id of ids) if (!this.cache.has(id)) this.failed.set(id,error.message);
      }).finally(() => {
        for (const id of ids) this.inflight.delete(id);
        this.requests.delete(controller);
        if (!this.closed) { this.pump(); this.changed(); }
      });
    }
  }

  readiness() {
    const wanted = this.wanted();
    let ready = 0, error = null;
    for (const id of wanted) {
      if (this.cache.has(id)) ready++;
      error ||= this.failed.get(id);
    }
    return {ready, total:wanted.size, complete:ready === wanted.size, error};
  }

  readyFrames(frame) {
    let end = frame;
    while (end < this.plan.frames.length && this.cache.has(this.plan.frames[end])) end++;
    return end-frame;
  }
  image(frame) { return this.cache.get(this.plan.frames[frame]); }
  error(frame) { return this.failed.get(this.plan.frames[frame]); }
  close() {
    this.closed = true;
    for (const controller of this.inflight.values()) controller.abort();
    for (const image of this.cache.values()) image.close?.();
    this.cache.clear();
  }
}
