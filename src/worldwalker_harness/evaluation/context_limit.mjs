export function installContextLimit(session, settingsManager) {
  let reached = false;
  session.subscribe(event => {
    if (reached || event.type !== 'message_end' || event.message?.role !== 'assistant' || event.message.stopReason !== 'error') return;
    const match = /Requested token count exceeds the model's maximum context length of (\d+) tokens\. You requested a total of (\d+) tokens: (\d+) tokens from the input messages and (\d+) tokens for the completion/.exec(event.message.errorMessage || '');
    if (!match) return;
    const [limit,total,input,reserved] = match.slice(1).map(Number);
    if (limit <= 0 || input + reserved !== total || total <= limit) return;
    reached = true;
    settingsManager.applyOverrides({compaction:{enabled:false},retry:{enabled:false}});
    void session.abort();
  });
  return {get reached() {return reached;}};
}
