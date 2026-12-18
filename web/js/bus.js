// Notify panels when a control changes the prompt preview.
const hub = document.createElement('div');

export function emit(name, detail) {
  hub.dispatchEvent(new CustomEvent(name, { detail }));
}

export function on(name, fn) {
  hub.addEventListener(name, (e) => fn(e.detail));
}
