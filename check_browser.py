"""Optional browser QA. Run after build.py with Playwright and a Chromium browser."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright

import matching as m

OUT = Path(__file__).resolve().parent / "outputs"


def launch(playwright):
    executable = os.environ.get("CHROMIUM_PATH")
    return playwright.chromium.launch(headless=True, executable_path=executable)


def check_demo(browser):
    errors, requests, checks = [], [], []
    page = browser.new_page(viewport={"width": 1440, "height": 960})
    page.set_default_timeout(4000)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda e: errors.append(e.text) if e.type == "error" else None)
    page.on("request", lambda r: requests.append(r.url) if r.url.startswith("http") else None)
    page.goto((OUT / "demo.html").as_uri())
    page.context.set_offline(True)

    def verify(title, condition):
        if not condition:
            raise AssertionError((title, errors))
        checks.append(title)

    def text(selector):
        return page.locator("#" + selector).inner_text()

    def tab(view):
        page.locator(f'nav [data-page="{view}"]').click()

    def pick(name):
        page.locator(".fund").filter(has_text=name).click()

    def fits():
        return page.evaluate("document.documentElement.scrollWidth <= innerWidth")

    verify("Embedded illustration loaded", page.locator(".hero img").evaluate("img=>img.naturalWidth===960"))
    verify("Initial priority fund and RM10 match", text("amount") == "RM20" and
           page.locator('input[name="fund"]:checked').input_value() == "Foster supplies")
    page.click("#learn")
    verify("Model rates and release forecast", page.locator("#rates tr").count() == 6 and
           "489" in text("release-info"))
    page.keyboard.press("Escape")
    pick("Food pantry")
    page.locator(".amounts label").nth(1).click()
    verify("Larger gift receives a capped match", text("amount") == "RM35")
    page.evaluate("() => { $('give').click(); $('give').click(); }")
    verify("One debit per visit", "RM190" in text("left") and page.locator("#again").is_visible())
    page.click("#again")
    verify("Repeat gift outside priority funds is unmatched", text("amount") == "RM25")
    page.click("#give")
    tab("activity")
    verify("Ledger reconciles both gifts", (text("gross"), text("donor"), text("sponsor")) ==
           ("RM60", "RM50", "RM10"))
    with TemporaryDirectory() as tmp:
        with page.expect_download() as downloaded:
            page.click("#export")
        file = Path(tmp) / "simulation.csv"
        downloaded.value.save_as(file)
        rows = file.read_text().splitlines()
        verify("CSV is synthetic and reconciles", rows[1:] ==
               ["1,Food pantry,25,10,35,true", "2,Food pantry,25,0,25,true"])
    tab("gift")
    page.click("#late")
    verify("Skip opens all remaining matches without phantom donations",
           "509" in text("phase") and text("amount") == "RM35" and "RM190" in text("left"))
    page.evaluate("() => { for (let i=0;i<19;i++){ $('give').click(); $('again').click(); } }")
    verify("No match once exhausted", text("amount") == "RM25" and "RM0" in text("left"))
    page.click("#give")
    tab("activity")
    verify("Sponsor spending never exceeds the limit", text("sponsor") == "RM200" and text("gross") == "RM750")
    tab("gift")
    page.click("#reset")
    tab("activity")
    verify("Reset clears activity", text("gross") == "RM0" and page.locator("#empty").is_visible())

    tab("gift")
    # Replay full synthetic sequences at their original visit numbers. Compare the
    # actual UI decision and ledger with Python for each independent 1,000-visit stream.
    model = m.fit(m.pilot(m.RATES, m.TRAIN_SEED))
    for scenario, rates in m.scenarios().items():
        stream = list(m.stress_stream(rates, 1_500_000))
        expected = m.campaign(stream, m.priorities(model), m.CAP, "shared", m.release_schedule(model))
        actual = page.evaluate("""stream => {
          reset();
          for (const [i,[name,plain,offered]] of stream.entries()) {
            funds.find(node => node.value === name).checked = true;
            startVisit(i+1);
            if ($("amount").textContent === "RM20" ? offered : plain) $("give").click();
          }
          return [ledger.length*10, (slots-remaining)*10,
            Object.fromEntries(names.map(f=>[f,ledger.filter(g=>g.name===f && g.match).length]))];
        }""", stream)
        verify("Browser and Python agree over 1,000 visits under " + scenario, actual == list(expected))
    page.evaluate("() => { reset(); startVisit(1000); $('give').click(); $('again').click(); }")
    verify("Cycle ends at 1,000 visits", page.locator("#again").is_hidden() and "complete" in text("status"))
    tab("lab")
    verify("Default economics", text("net") == "RM793.66" and text("delta") == "+RM33.57")
    page.fill("#fee", "120")
    verify("Invalid fees suppress output", page.locator("#invalid").is_visible() and
           page.locator("#net").is_hidden())
    for name in ("fee", "flat", "hosting"):
        page.fill("#" + name, "0")
    verify("Zero fees and hosting preserve gross", text("net") == text("projection"))
    saved = json.loads((OUT / "results.json").read_text())["validation"]["results"]
    for size, data in saved.items():
        page.select_option("#size", size)
        for case, pools in data["scenarios"].items():
            page.select_option("#scenario", case)
            for cap, rules in pools.items():
                page.select_option("#cap", cap)
                verify(f"Lab agrees with notebook for {size}, {case}, RM{cap}",
                       text("projection") == f'RM{rules["shared"]["gross"]:.2f}' and
                       text("reach") == f'{rules["shared"]["funds_reached"]:.2f} / 6' and
                       page.locator("#bars .bar").count() == 6)
    tab("plan")
    verify("Plan matches the notebook", "Foster supplies and Vaccinations" in text("plan-summary"))
    for control, bad in [("plan-cap", "65"), ("plan-cap", "500"), ("plan-n","0"),
                         ("gifts-0-0","-1"), ("gifts-4-1","2001"), ("gifts-3-0","0.1")]:
        page.fill("#"+control, bad)
        verify(f"Reject {control} = {bad}", page.locator("#apply-plan").is_disabled())
        page.click("#sample")
    page.click("#no-lift")
    verify("Weak pilot falls back", "No priority pair" in text("plan-summary"))
    page.fill("#plan-cap","100")
    page.click("#apply-plan")
    page.click("#cancel-change")
    tab("activity")
    verify("Cancelled plan preserves history", text("gross") == "RM20")
    tab("plan")
    page.click("#apply-plan")
    page.click("#confirm-change")
    pick("Food pantry")
    page.click("#give")
    page.click("#again")
    verify("Weak pilot allows a second match", text("amount") == "RM20" and "RM90" in text("left"))
    tab("plan")
    page.click("#new-ranking")
    page.fill("#plan-cap","130")
    verify("New pilot changes priority", "Rescue transport and Food pantry" in text("plan-summary"))
    page.click("#apply-plan")
    page.click("#confirm-change")
    verify("Custom budget applied", text("available") == "13 of 13 matches left" and
           page.locator('input[name="fund"]:checked').input_value() == "Rescue transport")
    page.click("#reset")
    verify("Reset restores standard plan", text("pool-cap") == "RM200" and text("amount") == "RM20")
    for seed, n in [(6,200),(42,2000),(170,2000),(103,100)]:
        fit = m.fit(m.pilot(m.RATES, seed, n))
        counts = {name:[pair[0] for pair in e.counts] for name,e in fit.items()}
        candidate = page.evaluate("([n,c]) => fitPlan(300,n,c)", [n,counts])
        verify(f"Fresh fit, seed {seed}, agrees across languages",
               candidate["early"] == list(m.priorities(fit)) and
               candidate["schedule"] == m.release_schedule(fit, 300) and
               all(candidate["rates"][f] == [e.plain,e.offered] for f,e in fit.items()))
    for width in (320, 390, 560, 768, 820, 1024, 1440):
        page.set_viewport_size({"width":width, "height":900})
        for name in ("plan", "lab", "activity", "gift"):
            tab(name)
            verify(f"{name} fits at {width}px", fits())
        page.click("#learn")
        page.locator("#method summary").click()
        verify(f"Method fits at {width}px", page.locator("#method").evaluate("e => e.scrollWidth <= e.clientWidth"))
        page.keyboard.press("Escape")
    verify("No external requests", not requests)
    verify("No page or console errors", not errors)
    page.close()
    return checks


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = launch(pw)
        try:
            checks = check_demo(browser)
            (OUT / "browser-checks.json").write_text(json.dumps(checks, indent=2) + "\n")
            print(len(checks), "browser checks passed")
        finally:
            browser.close()
