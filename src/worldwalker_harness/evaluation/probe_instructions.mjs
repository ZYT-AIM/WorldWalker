import assert from 'node:assert/strict';
export function createInstructionsProbe(provider) {
  if (provider !== 'remote-api') return {};
  const systemPrompt = 'You are a navigation protocol test assistant. Follow the user requests and use only the supplied tools.';
  const responses = [];
  const effective = [];
  return {
    systemPrompt,
    onPayload(payload) {
      assert.equal(payload.instructions, systemPrompt, 'original system prompt must be top-level instructions');
      assert(!payload.input.some(m => ['system', 'developer'].includes(m.role)), 'duplicate system prompt in input');
    },
    fetch: async (input, init) => {
      const response = await globalThis.fetch(input, init);
      responses.push(response.clone().text());
      return response;
    },
    async verify() {
      for (const body of await Promise.all(responses)) {
        const events = body.split('\n').filter(line => line.startsWith('data: ')).flatMap(line => {
          try { return [JSON.parse(line.slice(6))]; } catch { return []; }
        });
        const instructions = events.filter(e => typeof e.response?.instructions === 'string')
          .map(e => e.response.instructions);
        assert(instructions.length, 'server did not report effective response.instructions');
        assert(instructions.every(value => value === systemPrompt), 'server changed or injected instructions');
        effective.push({exact_match: true, instructions_chars: systemPrompt.length});
      }
      assert(effective.length, 'no response instructions inspected');
      return effective;
    },
  };
}
