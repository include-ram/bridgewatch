"""Record a captioned demo video of the running BridgeWatch app.

Starts the app on a temporary copy of the app data (real decisions/audit log untouched),
drives headless Chrome through the demo story via the DevTools protocol, records the screen
with Page.startScreencast, and encodes an MP4 with imageio-ffmpeg.

    python demo/record_demo.py            -> demo/bridgewatch_demo.mp4
"""
import asyncio
import base64
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image
from tornado.websocket import websocket_connect

ROOT = Path(__file__).resolve().parents[1]
OUTFILE = ROOT / "demo" / "bridgewatch_demo.mp4"
CHROME = r"C:/Program Files/Google/Chrome/Application/chrome.exe"
PORT, DBG = 8530, 9340
W, H, FPS = 1440, 900, 12
sys.stdout.reconfigure(encoding="utf-8")


# ------------------------------------------------------------------ app server
def start_app():
    tmp = Path(tempfile.mkdtemp(prefix="bw_demo_"))
    for n in ("findings.json", "reports.json", "bridgewatch.sqlite", "split.json", "report_index.json"):
        if (ROOT / "out" / n).exists():
            shutil.copy2(ROOT / "out" / n, tmp / n)
    env = dict(os.environ, BRIDGEWATCH_OUT=str(tmp))
    srv = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app.py", "--server.headless", "true",
                            "--server.port", str(PORT)], cwd=ROOT, env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(200):
        try:
            if urllib.request.urlopen(f"http://localhost:{PORT}/_stcore/health", timeout=2).status == 200:
                return srv, tmp
        except Exception:
            time.sleep(0.3)
    raise RuntimeError("app did not start")


# ------------------------------------------------------------------ browser driver
class Browser:
    def __init__(self, ws):
        self.ws, self.n, self.pending, self.frames = ws, 0, {}, []

    async def reader(self):
        while True:
            raw = await self.ws.read_message()
            if raw is None:
                print("  [reader] websocket closed by browser; frames so far:", len(self.frames))
                return
            msg = json.loads(raw)
            if "id" in msg and msg["id"] in self.pending:
                self.pending.pop(msg["id"]).set_result(msg.get("result", {}))
            elif msg.get("method") == "Page.screencastFrame":
                p = msg["params"]
                self.frames.append((p["metadata"]["timestamp"], p["data"]))
                await self.send("Page.screencastFrameAck", sessionId=p["sessionId"], wait=False)

    async def send(self, method, wait=True, **params):
        self.n += 1
        mid = self.n
        fut = asyncio.get_event_loop().create_future()
        if wait:
            self.pending[mid] = fut
        self.ws.write_message(json.dumps({"id": mid, "method": method, "params": params}))
        return await asyncio.wait_for(fut, 120) if wait else None

    async def js(self, expr):
        r = await self.send("Runtime.evaluate", expression=expr, returnByValue=True, awaitPromise=True)
        return r.get("result", {}).get("value")

    async def wait(self, expr, secs=60):
        for _ in range(int(secs * 4)):
            if await self.js(expr):
                return True
            await asyncio.sleep(0.25)
        print("  (timeout waiting for)", expr[:80])
        return False

    async def idle(self, settle=1.0):
        await asyncio.sleep(0.6)
        await self.wait("!document.querySelector('[data-testid=stStatusWidget]')", 90)
        await asyncio.sleep(settle)

    async def caption(self, text):
        print(f"[{time.strftime('%H:%M:%S')}] {text}")
        await self.js(f"""(()=>{{let d=document.getElementById('demo-cap');
          if(!d){{d=document.createElement('div');d.id='demo-cap';document.body.appendChild(d);
          Object.assign(d.style,{{position:'fixed',left:'24px',top:'14px',zIndex:2147483647,padding:'10px 18px',
          background:'rgba(20,45,80,.92)',color:'#fff',font:'600 20px system-ui,Segoe UI,sans-serif',
          borderRadius:'10px',boxShadow:'0 4px 18px rgba(0,0,0,.3)',maxWidth:'1050px'}});}}
          d.textContent={json.dumps(text)};}})()""")

    async def card(self, title, sub, secs):
        await self.js(f"""(()=>{{let c=document.createElement('div');c.id='demo-card';
          Object.assign(c.style,{{position:'fixed',inset:'0',zIndex:2147483647,background:'#123a63',color:'#fff',
          display:'flex',flexDirection:'column',alignItems:'center',justifyContent:'center',
          font:'600 46px system-ui,Segoe UI,sans-serif',textAlign:'center',padding:'40px'}});
          c.innerHTML={json.dumps(f"<div>{title}</div><div style='font:400 24px system-ui;margin-top:22px;"
                                  f"max-width:1000px;line-height:1.5;opacity:.92'>{sub}</div>")};
          document.body.appendChild(c);}})()""")
        await asyncio.sleep(secs)
        await self.js("document.getElementById('demo-card')?.remove()")

    async def click_text(self, selector, text, exact=False):
        ok = await self.js(f"""(()=>{{const t={json.dumps(text)};
          const el=[...document.querySelectorAll({json.dumps(selector)})].filter(e=>e.offsetParent!==null)
            .find(e=>{'e.innerText.trim()===t' if exact else 'e.innerText.includes(t)'});
          if(!el) return false; el.scrollIntoView({{block:'center'}}); el.click(); return true;}})()""")
        if not ok:
            print("  (not found)", selector, text)
        return ok

    async def scroll_to(self, text, block="start"):
        await self.js(f"""(()=>{{const el=[...document.querySelectorAll('h1,h2,h3,h4,p,summary,span,div')]
          .filter(e=>e.offsetParent!==null&&e.children.length<3).find(e=>e.innerText&&e.innerText.trim().startsWith({json.dumps(text)}));
          if(el) el.scrollIntoView({{behavior:'smooth',block:{json.dumps(block)}}});}})()""")
        await asyncio.sleep(1.2)

    async def type(self, text):
        await self.send("Input.insertText", text=text)

    async def key(self, key, code, vk):
        for t in ("keyDown", "keyUp"):
            await self.send("Input.dispatchKeyEvent", type=t, key=key, code=code, windowsVirtualKeyCode=vk)

    async def select_bridge(self, query):
        """Pick a bridge in the Bridge dropdown and confirm the page heading switched to it."""
        shown = f"[...document.querySelectorAll('h3')].some(h=>h.offsetParent!==null&&h.innerText.startsWith({json.dumps(query)}))"
        for attempt in range(4):
            await self.idle(0.8)
            await self.key("Escape", "Escape", 27)
            await self.js("""(()=>{const s=[...document.querySelectorAll('[data-testid=stSelectbox]')]
              .find(e=>e.offsetParent!==null&&e.innerText.includes('Bridge (flagged'));
              s.scrollIntoView({block:'center'}); const i=s.querySelector('input'); i.focus();
              s.querySelector('[data-baseweb=select] > div').click();})()""")
            await asyncio.sleep(0.8)
            await self.type(query)
            await self.wait("[...document.querySelectorAll('[role=option]')].some(o=>o.innerText.startsWith("
                            + json.dumps(query) + "))", 8)
            await self.key("Enter", "Enter", 13)
            await self.idle(1.5)
            if await self.wait(shown, 10):
                return True
            print(f"  (retry select {query}, attempt {attempt + 1})")
        return False

    async def ask_chat(self, question):
        """Type into the chat's text field, confirm it's there, send, and confirm it was sent."""
        for attempt in range(4):
            await self.key("Escape", "Escape", 27)
            await self.js("(()=>{const i=document.querySelector('.st-key-bw_chat input[type=text]');"
                          "i.scrollIntoView({block:'center'}); i.click(); i.focus(); i.select();})()")
            await asyncio.sleep(0.4)
            await self.type(question)
            await asyncio.sleep(0.6)
            val = await self.js("document.querySelector('.st-key-bw_chat input[type=text]')?.value")
            if val != question:
                print(f"  (retry typing, attempt {attempt + 1}: field has {val!r})")
                continue
            await self.click_text(".st-key-bw_chat button", "Send", exact=True)
            if await self.wait("(()=>{const c=document.querySelector('.st-key-bw_chat_conv');"
                               "return c && c.innerText.includes('You:')})()", 20):
                return True
        return False


# ------------------------------------------------------------------ the story
async def story(b: Browser):
    await b.card("🌉 BridgeWatch",
                 "Massachusetts bridge inspection reports → cited, ranked actions,<br>"
                 "with an engineer signing off on every one.", 4)
    await b.caption("1 · Queue: critical findings with no matching repair, most urgent first")
    await asyncio.sleep(4)
    await b.click_text("summary", "B-16-061 4RM Boston")
    await b.idle(2.5)
    await b.caption("Each flag shows what the report says, the evidence, and Approve / Reject / Field check")
    await b.click_text("button", "Details")
    await asyncio.sleep(4)
    await b.key("Escape", "Escape", 27)
    await asyncio.sleep(0.8)

    await b.caption("2 · Open in Bridge: the cited report page, beside the bridge's ratings")
    await b.click_text("button", "Open in Bridge")
    await b.idle(2.5)
    await b.js("window.scrollTo(0,0); document.querySelector('[data-testid=stMain]')?.scrollTo(0,0)")
    await asyncio.sleep(4)

    await b.caption("3 · A real public report (A-13-023) vs the official NBI record — kept separate")
    await b.select_bridge("A-13-023")
    await asyncio.sleep(2)
    await b.click_text("button", "5 · 📄 p.1")
    await b.idle(2)
    await b.caption("Click a report value → the PDF page opens with the exact cell highlighted")
    await asyncio.sleep(5)
    await b.click_text("button", "6 · 🗂 NBI")
    await b.idle(1.5)
    await b.caption("Click the NBI value → the database record (DERIVED), never shown as PDF evidence")
    await asyncio.sleep(4.5)

    await b.caption("4 · Bridge Brief: a shareable PDF for the engineer, updated live")
    await b.select_bridge("A-13-001")
    await b.click_text("summary", "Bridge Brief (PDF)")
    await b.idle(3)
    await b.js("(()=>{const im=[...document.querySelectorAll('[data-testid=stImage] img, img')]"
               ".filter(i=>i.offsetParent!==null&&(i.alt||'').length>=0&&i.naturalHeight>800);"
               "if(im.length) im[0].scrollIntoView({behavior:'smooth',block:'start'});})()")
    await asyncio.sleep(4)
    await b.js("document.querySelector('[data-testid=stMain]')?.scrollBy({top:420,behavior:'smooth'})")
    await asyncio.sleep(3.5)

    await b.caption("5 · Ask in plain English — answers cite report pages and label every source")
    await b.js("window.scrollTo(0,0); document.querySelector('[data-testid=stMain]')?.scrollTo(0,0)")
    await b.click_text("button", "Ask BridgeWatch")
    await b.idle(1.5)
    await b.ask_chat("Has anything been done about the scour finding on this bridge?")
    await b.caption("5 · Ask: the agent calls real tools on the data (live, ~10 s)")
    await b.wait("(()=>{const c=document.querySelector('.st-key-bw_chat');"
                 "return c && /F001|scour work order/i.test(c.innerText) && "
                 "!document.querySelector('[data-testid=stStatusWidget]')})()", 120)
    await asyncio.sleep(1)
    await b.js("document.querySelector('.st-key-bw_chat_conv')?.scrollTo(0,0)")
    await asyncio.sleep(7)
    await b.caption("Open evidence → straight to the cited page, highlighted")
    await b.click_text(".st-key-bw_chat button", "Open evidence")
    await b.idle(2)
    await b.click_text(".st-key-bw_chat button", "Minimize")
    await b.idle(1)
    await b.js("window.scrollTo(0,0); document.querySelector('[data-testid=stMain]')?.scrollTo(0,0)")
    await asyncio.sleep(5)

    await b.caption("6 · Data can be corrected in real time — originals kept, every change logged")
    await b.click_text("button,[role=tab]", "Data", exact=True)
    await b.idle(1.5)
    await b.click_text("label", "Edit data (corrections)")
    await b.idle(2.5)
    await asyncio.sleep(5)

    await b.js("document.getElementById('demo-cap')?.remove()")
    await b.card("BridgeWatch",
                 "Every claim cited · PUBLIC / DERIVED / SIMULATED labelled · engineer signs off<br>"
                 "Data checked against the official FHWA NBI · 56 automated tests<br><br>"
                 "github.com/include-ram/bridgewatch", 5)


async def main():
    prof = tempfile.mkdtemp(prefix="cdp_demo_")
    chrome = subprocess.Popen([CHROME, "--headless=new", "--disable-gpu", f"--remote-debugging-port={DBG}",
                               f"--user-data-dir={prof}", f"--window-size={W},{H}", "about:blank"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(60):
            try:
                page = next(t for t in json.loads(urllib.request.urlopen(f"http://127.0.0.1:{DBG}/json").read())
                            if t["type"] == "page")
                break
            except Exception:
                time.sleep(0.3)
        ws = await websocket_connect(page["webSocketDebuggerUrl"], max_message_size=500 * 1024 * 1024)
        b = Browser(ws)
        asyncio.ensure_future(b.reader())
        await b.send("Emulation.setDeviceMetricsOverride", width=W, height=H, deviceScaleFactor=1, mobile=False)
        await b.send("Page.enable")
        await b.send("Page.navigate", url=f"http://localhost:{PORT}/")
        await b.wait("!!document.querySelector('.st-key-bw_fab button')", 120)
        await b.idle(2)
        await b.send("Page.startScreencast", format="jpeg", quality=85, maxWidth=W, maxHeight=H, everyNthFrame=1)
        await asyncio.sleep(0.5)
        await story(b)
        await asyncio.sleep(0.5)
        await b.send("Page.stopScreencast")
        ws.close()
        return b.frames
    finally:
        chrome.terminate()


def encode(frames):
    frames.sort(key=lambda f: f[0])
    t0, t1 = frames[0][0], frames[-1][0]
    OUTFILE.parent.mkdir(exist_ok=True)
    writer = imageio.get_writer(OUTFILE, fps=FPS, codec="libx264", quality=8, macro_block_size=4)
    i, img, n = 0, None, 0
    t = t0
    while t <= t1 + 0.5:
        while i < len(frames) and frames[i][0] <= t:
            img = np.asarray(Image.open(io.BytesIO(base64.b64decode(frames[i][1]))).convert("RGB")
                             .resize((W, H)))
            i += 1
        writer.append_data(img)
        n += 1
        t += 1 / FPS
    writer.close()
    return n / FPS


if __name__ == "__main__":
    srv, tmp = start_app()
    try:
        frames = asyncio.run(main())
    finally:
        srv.terminate()
        srv.wait(10)
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"captured {len(frames)} frames")
    secs = encode(frames)
    print(f"wrote {OUTFILE} ({secs:.0f} s, {OUTFILE.stat().st_size / 1e6:.1f} MB)")
