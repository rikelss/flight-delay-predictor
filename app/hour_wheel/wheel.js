const ITEM = 36;
const RENDER = "streamlit:render";

const Streamlit = {
  events: new EventTarget(),
  listening: false,
  seenRender: false,
  setComponentReady() {
    if (!this.listening) {
      window.addEventListener("message", (event) => {
        const data = event.data || {};
        if (data.type !== RENDER) return;
        this.seenRender = true;
        this.events.dispatchEvent(new CustomEvent(RENDER, {
          detail: { args: data.args || {} },
        }));
      });
      this.listening = true;
    }
    window.parent.postMessage({
      isStreamlitMessage: true,
      type: "streamlit:componentReady",
      apiVersion: 1,
    }, "*");
  },
  setFrameHeight(height) {
    window.parent.postMessage({
      isStreamlitMessage: true,
      type: "streamlit:setFrameHeight",
      height,
    }, "*");
  },
  setComponentValue(value) {
    window.parent.postMessage({
      isStreamlitMessage: true,
      type: "streamlit:setComponentValue",
      value,
      dataType: "json",
    }, "*");
  },
};

const scroller = document.getElementById("scroller");
const rows = [];
const padTop = document.createElement("div");
padTop.className = "pad";
scroller.appendChild(padTop);
for (let hour = 0; hour < 24; hour += 1) {
  const row = document.createElement("div");
  row.className = "row";
  row.textContent = String(hour).padStart(2, "0");
  scroller.appendChild(row);
  rows.push(row);
}
const padBottom = document.createElement("div");
padBottom.className = "pad";
scroller.appendChild(padBottom);

let current = null;
let silent = false;
let timer = null;

function paint(hour) {
  rows.forEach((row, index) => row.classList.toggle("on", index === hour));
}

let alignToken = 0;

function align(hour) {
  const token = ++alignToken;
  const target = hour * ITEM;
  let attempt = 0;
  function step() {
    if (token !== alignToken) return;
    silent = true;
    scroller.scrollTop = target;
    if (Math.abs(scroller.scrollTop - target) > 1 && attempt < 12) {
      attempt += 1;
      window.requestAnimationFrame(step);
      return;
    }
    window.setTimeout(() => {
      if (token === alignToken) silent = false;
    }, 80);
  }
  step();
}

function place(hour, emit) {
  const next = Math.max(0, Math.min(23, hour));
  paint(next);
  align(next);
  if (emit && next !== current) {
    current = next;
    Streamlit.setComponentValue(next);
  } else {
    current = next;
  }
}

function settle() {
  const next = Math.max(0, Math.min(23, Math.round(scroller.scrollTop / ITEM)));
  place(next, true);
}

scroller.addEventListener("scroll", () => {
  if (silent) return;
  const next = Math.max(0, Math.min(23, Math.round(scroller.scrollTop / ITEM)));
  paint(next);
  window.clearTimeout(timer);
  timer = window.setTimeout(settle, 90);
}, { passive: true });

Streamlit.events.addEventListener(RENDER, (event) => {
  const hour = Number(event.detail.args.value);
  if (!Number.isInteger(hour)) return;
  if (current === null || hour !== current) place(hour, false);
});

place(18, false);
Streamlit.setComponentReady();
Streamlit.setFrameHeight(180);

const readyTimer = window.setInterval(() => {
  if (Streamlit.seenRender) {
    window.clearInterval(readyTimer);
    return;
  }
  Streamlit.setComponentReady();
  Streamlit.setFrameHeight(180);
}, 150);
