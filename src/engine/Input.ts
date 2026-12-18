// Keyboard / mouse / pointer-lock input.

export class Input {
  keys = new Set<string>();
  pressed = new Set<string>();
  mouseDX = 0;
  mouseDY = 0;
  buttons = 0;
  clicked = 0; // bitmask of buttons pressed this frame
  released = 0;
  wheel = 0;
  locked = false;
  el: HTMLElement;
  onLockChange?: (locked: boolean) => void;
  private handlers: [EventTarget, string, EventListener][] = [];

  constructor(el: HTMLElement) {
    this.el = el;
    const on = (t: EventTarget, n: string, f: EventListener, o?: AddEventListenerOptions) => {
      t.addEventListener(n, f, o);
      this.handlers.push([t, n, f]);
    };
    on(window, 'keydown', (e) => {
      const k = (e as KeyboardEvent).code;
      if (!this.keys.has(k)) this.pressed.add(k);
      this.keys.add(k);
      if (this.locked && ['Space', 'Tab', 'KeyF', 'ControlLeft', 'AltLeft', 'Digit1'].includes(k)) e.preventDefault();
    });
    on(window, 'keyup', (e) => this.keys.delete((e as KeyboardEvent).code));
    on(window, 'blur', () => {
      this.keys.clear();
      this.buttons = 0;
    });
    on(document, 'mousemove', (e) => {
      if (!this.locked) return;
      const m = e as MouseEvent;
      this.mouseDX += m.movementX;
      this.mouseDY += m.movementY;
    });
    on(el, 'mousedown', (e) => {
      const m = e as MouseEvent;
      if (!this.locked) return;
      this.buttons |= 1 << m.button;
      this.clicked |= 1 << m.button;
      e.preventDefault();
    });
    on(window, 'mouseup', (e) => {
      const m = e as MouseEvent;
      if (this.buttons & (1 << m.button)) this.released |= 1 << m.button;
      this.buttons &= ~(1 << m.button);
    });
    on(el, 'contextmenu', (e) => e.preventDefault());
    on(
      window,
      'wheel',
      (e) => {
        if (!this.locked) return;
        this.wheel += Math.sign((e as WheelEvent).deltaY);
      },
      { passive: true },
    );
    on(document, 'pointerlockchange', () => {
      this.locked = document.pointerLockElement === this.el;
      if (!this.locked) {
        this.buttons = 0;
        this.keys.clear();
      }
      this.onLockChange?.(this.locked);
    });
  }

  lock() {
    const r = this.el.requestPointerLock?.() as unknown;
    if (r && typeof (r as Promise<void>).catch === 'function') (r as Promise<void>).catch(() => {});
  }
  unlock() {
    if (document.pointerLockElement) document.exitPointerLock();
  }
  down(code: string) {
    return this.keys.has(code);
  }
  hit(code: string) {
    return this.pressed.has(code);
  }
  endFrame() {
    this.pressed.clear();
    this.mouseDX = 0;
    this.mouseDY = 0;
    this.clicked = 0;
    this.released = 0;
    this.wheel = 0;
  }
  dispose() {
    for (const [t, n, f] of this.handlers) t.removeEventListener(n, f);
  }
}
