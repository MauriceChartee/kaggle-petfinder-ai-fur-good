"""Rebuild local gallery images and an actual browser walkthrough. No network or audio."""
from pathlib import Path
import subprocess
import tempfile

import imageio_ffmpeg
from playwright.sync_api import sync_playwright

from check_browser import OUT, launch

GALLERY = OUT / "gallery"
FPS = 24


def gallery(browser):
    page = browser.new_page(viewport={"width": 1440, "height": 960}, device_scale_factor=1.5)
    page.goto((OUT / "demo.html").as_uri())
    page.context.set_offline(True)
    page.screenshot(path=GALLERY / "01-gift.png", full_page=True)
    page.locator('nav [data-page="plan"]').click()
    page.screenshot(path=GALLERY / "05-planner.png", full_page=True)
    page.locator('nav [data-page="lab"]').click()
    page.screenshot(path=GALLERY / "02-sponsor-lab.png", full_page=True)
    page.locator('nav [data-page="gift"]').click()
    page.locator(".fund").filter(has_text="Food pantry").click()
    page.click("#give")
    page.click("#again")
    page.locator(".amounts label").last.click()
    page.click("#give")
    page.click("#again")
    page.locator(".fund").filter(has_text="Vaccinations").click()
    page.locator(".amounts label").first.click()
    page.click("#give")
    page.locator('nav [data-page="activity"]').click()
    page.screenshot(path=GALLERY / "03-activity.png")
    page.reload()
    page.set_viewport_size({"width": 390, "height": 844})
    page.screenshot(path=GALLERY / "04-mobile.png", full_page=True)
    page.set_viewport_size({"width": 1280, "height": 720})
    # The cover uses the product's own mark, font and generated illustration.
    page.evaluate("""() => {
      const pets = document.querySelector('.hero img'), brand = document.querySelector('.brand');
      const cover = document.createElement('main');
      cover.innerHTML = '<div><h1>Small gift.<br><em>Twice the care.</em></h1>'+
        '<p>One sponsor pool. Six rescue funds.<br>Which gifts should earn a match?</p></div>';
      cover.firstChild.prepend(brand);
      cover.append(pets);
      document.body.replaceChildren(cover);
    }""")
    page.add_style_tag(content="""
        body{background:#ffedcd}main{height:720px;position:relative;display:flex;align-items:center;padding:0 74px}
        main div{z-index:2}main img{position:absolute;width:590px;height:auto;right:30px;top:170px}
        .brand{font-size:33px;letter-spacing:-1.6px;gap:14px}.brand .paw{height:58px;width:58px}
        h1{font-size:96px;line-height:1.04;letter-spacing:-5px;margin:58px 0 30px}
        em{color:#116650}p{font-size:28px;line-height:1.38;color:#39594e;letter-spacing:-.4px}
    """)
    page.screenshot(path=GALLERY / "cover.png")
    page.close()


class ScreenCapture:
    """Capture real UI states and pointer movements, with a timed caption strip."""
    def __init__(self, browser, directory):
        self.page = browser.new_page(viewport={"width":1280, "height":720}, device_scale_factor=1.5)
        self.page.goto((OUT / "demo.html").as_uri())
        self.page.context.set_offline(True)
        self.page.set_default_timeout(4000)
        self.page.add_style_tag(content="""
          main.wrap{padding-bottom:525px}
          #narration{position:fixed;inset:auto 0 0 0;height:94px;z-index:1000;background:#0d352e;
            color:#fffdf6;display:flex;align-items:center;gap:26px;padding:0 58px;pointer-events:none}
          #narration strong{font-size:15px;text-transform:uppercase;letter-spacing:1.3px;color:#ffbe72;
            width:170px;flex-shrink:0;border-right:1px solid #6c8882;line-height:46px}
          #narration span{font-size:22px;line-height:1.32;letter-spacing:-.25px;font-weight:510}
          #cursor{position:fixed;z-index:1001;width:26px;height:26px;pointer-events:none;border:3px solid #fff;
            border-radius:50%;background:#df6334;box-shadow:0 0 0 2px #763514,0 2px 6px #0003;transform:translate(-50%,-50%)}
          #cursor.down{background:#143c34;box-shadow:0 0 0 6px #ffb664bb}
        """)
        self.page.evaluate("""() => {
            const caption = document.createElement('div'), dot = document.createElement('div');
            caption.id='narration'; caption.innerHTML='<strong></strong><span></span>';
            dot.id='cursor'; dot.hidden=true;
            document.body.append(caption,dot);
        }""")
        self.directory = directory
        self.frames = []
        self.position = None
        self.titles = []
        self.elapsed = 0

    def frame(self, duration=1/FPS):
        path = self.directory / f"capture-{len(self.frames):04}.jpg"
        self.page.screenshot(path=path, quality=96, animations="disabled")
        self.frames.append((path, duration))
        self.elapsed += duration

    def caption(self, title, words):
        self.page.evaluate("""([title,words]) => {
          document.querySelector('#narration strong').textContent=title;
          const line=document.querySelector('#narration span');
          line.textContent=words;
          if(line.offsetHeight>84) throw Error('Long caption');
        }""", [title, words])
        self.titles.append((self.elapsed, words))

    def scroll(self, selector=None, offset=50):
        self.page.evaluate("""([selector,offset]) => {
          window.scrollTo(0,selector ? document.querySelector(selector).getBoundingClientRect().top+scrollY-offset : 0);
          document.querySelector('#cursor').hidden=true;
        }""", [selector, offset])
        self.position = None

    def point(self, x, y, down=False):
        self.page.mouse.move(x, y)
        self.page.evaluate("""([x,y,down]) => {
            const dot=document.querySelector('#cursor');
            dot.hidden=false; dot.style.left=x+'px'; dot.style.top=y+'px';
            dot.classList.toggle('down',down);
        }""", [x,y,down])
        self.position = x, y

    def press(self, selector, option=None, position=.80):
        box = self.page.locator(selector).bounding_box()
        x = box["x"] + box["width"] * position
        y = box["y"] + box["height"] * .64
        assert 0 < y < 619, (selector,box)
        x0, y0 = self.position or (min(1240,x+85),min(608,y+100))
        for step in range(1,11):
            t = step/10
            u = t*t*(3-2*t)
            self.point(x0 + (x-x0)*u, y0 + (y-y0)*u)
            self.frame()
        self.point(x, y, True)
        self.frame(.17)
        if option is None:
            self.page.mouse.click(x,y)
        else:
            self.page.select_option(selector,option)
        self.page.evaluate("document.querySelector('#cursor').hidden=true")
        self.frame(.45)

    def film(self):
        self.caption("Shelter Match", "A sponsor offers RM200 for a rescue shelter. Which gifts should it match, and how can every fund get a chance?")
        self.frame(6)
        self.scroll(".gift-grid",30)
        self.caption("01   First gift", "Start with a gift to the food pantry. Each of six funds has a protected first match of RM10.")
        self.press(".fund:nth-child(3)")
        self.frame(2.4)
        self.press("#give")
        self.frame(2.4)
        self.caption("02   Next visit", "The first gift used one match. A second gift to the same fund now goes through without a sponsor top-up.")
        self.press("#again")
        self.frame(2.1)
        self.press("#give")
        self.frame(2.6)
        self.caption("03   Priority", "The model compares gift rates with and without matching. Vaccinations is one of two priority funds.")
        self.press("#again")
        self.press(".fund:nth-child(2)")
        self.frame(3.2)
        self.caption("03   Priority", "Change the gift to RM25. The sponsor still adds only RM10, so this visit sends RM35 to the simulated shelter.")
        self.press(".amounts label:nth-child(2)")
        self.frame(2.0)
        self.press("#give")
        self.frame(2.7)
        self.scroll()
        self.caption("04   Activity", "Three gifts total RM45 from donors and RM20 from the sponsor. No real money moves in this demo.")
        self.press('nav [data-page="activity"]')
        self.frame(5.2)
        self.caption("04   Activity", "In a live pilot, a verified shelter would receive confirmed gifts and draw each match once from a prepaid sponsor pool.")
        self.frame(6.0)
        self.caption("05   Release", "If the pool is spending slowly, matching opens to everyone sooner. Skip ahead without adding any gifts.")
        self.press('nav [data-page="gift"]')
        self.scroll(".gift-grid",30)
        self.frame(1.4)
        self.press("#late")
        self.press(".fund:nth-child(3)")
        self.frame(3.1)
        self.scroll()
        self.caption("06   Plan", "A shelter can try its own numbers. Each row compares two equally sized groups, with and without a match offer.")
        self.press('nav [data-page="plan"]')
        self.scroll(".plan-grid",12)
        self.frame(4.8)
        self.caption("06   Plan", "Change the pilot. The model now gives Rescue transport and Food pantry priority for extra matches.")
        self.scroll(".plan-grid", -22)
        self.press("#new-ranking")
        assert "Rescue transport and Food pantry" in self.page.inner_text("#plan-summary")
        self.frame(4.8)
        self.caption("06   Plan", "With equal giving rates, there is no evidence for picking favorites. Every fund can use extra matches.")
        self.press("#no-lift")
        self.frame(5.2)
        self.scroll()
        self.caption("07   Evidence", "The lab compares six rules on identical simulated visits. Each of 300 trials trains a new model on a fictional pilot.")
        self.press('nav [data-page="lab"]')
        self.frame(5.3)
        self.caption("07   Evidence", "With stable behavior, Shelter Match averaged RM33.57 more than first come per 1,000 visits. The data are synthetic.")
        assert self.page.inner_text("#delta") == "+RM33.57"
        self.frame(6.1)
        self.scroll(".lab-grid",18)
        self.caption("08   Costs", "Hosting and browser inference can cost RM0. After the example card fees, about RM794 remains for the shelter.")
        assert self.page.inner_text("#net") == "RM793.66"
        self.frame(6.4)
        self.scroll("#access",155)
        self.caption("09   Access", "Every fund got a match in all 300 stable months. Pacing alone raised RM6.83 more but reached only 3.10 funds on average.")
        self.frame(6.3)
        self.scroll()
        self.caption("10   Stress test", "If donor response changes after training, the advantage disappears. The uncertainty interval now includes zero.")
        self.press("#scenario","shifted")
        self.frame(5.6)
        self.caption("10   Stress test", "If offers discourage giving in the top two funds, the strategy loses RM22.30 against first come. Pause and investigate.")
        self.press("#scenario","adverse")
        assert self.page.inner_text("#delta") == "−RM22.30"
        self.frame(5.5)
        self.caption("Next step", "A real pilot would compare net receipts and access against first come before asking more shelters to adopt it.")
        self.press('nav [data-page="gift"]')
        self.page.evaluate("document.querySelector('#reset').click()")
        self.scroll()
        self.frame(5.8)

    def encode(self):
        def stamp(t):
            ms = round(1000*t)
            return f"00:{ms//60000:02d}:{(ms//1000)%60:02d}.{ms%1000:03d}"
        vtt = ["WEBVTT", ""]
        for (start, words), (end, _) in zip(self.titles,self.titles[1:]+[(self.elapsed,"")]):
            vtt += [stamp(start) + " --> " + stamp(end), words, ""]
        (OUT / "walkthrough.vtt").write_text("\n".join(vtt))
        # Give every frame an explicit index so time bases cannot accumulate
        # rounding errors across still holds and short pointer movements.
        elapsed = 0
        frame_index = 0
        for path, duration in self.frames:
            elapsed += duration
            while frame_index < round(elapsed * FPS):
                (self.directory / f"frame-{frame_index:05}.jpg").symlink_to(path.name)
                frame_index += 1
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
                        "-y","-framerate",str(FPS),"-i",str(self.directory / "frame-%05d.jpg"),"-an",
                        "-vf",f"fps={FPS},format=yuv420p","-c:v","libx264","-preset","veryfast",
                        "-crf","16","-movflags","+faststart",str(OUT / "walkthrough.mp4")],check=True)
        print(f"Recorded {len(self.frames)} states over {self.elapsed:.1f} seconds.")


if __name__ == "__main__":
    GALLERY.mkdir(exist_ok=True, parents=True)
    with sync_playwright() as pw, tempfile.TemporaryDirectory() as tmp:
        browser = launch(pw)
        try:
            gallery(browser)
            capture = ScreenCapture(browser, Path(tmp))
            capture.film()
            capture.encode()
        finally:
            browser.close()
