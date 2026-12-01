// Drive the real vision-det-audit web app in Chromium and capture PNG frames for docs/demo.gif.
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');

const [url = 'http://127.0.0.1:8765', outDir = 'frames'] = process.argv.slice(2);

(async () => {
  fs.mkdirSync(outDir, { recursive: true });
  const browser = await chromium.launch({ args: ['--font-render-hinting=none'] });
  const page = await browser.newPage({ viewport: { width: 1000, height: 625 }, deviceScaleFactor: 1 });
  const frames = [];

  const shot = async (ms) => {
    const file = `f${String(frames.length).padStart(3, '0')}.png`;
    await page.screenshot({ path: path.join(outDir, file) });
    frames.push({ file, ms });
  };

  const waitReady = async () => {
    await page.waitForFunction(() => document.querySelector('#summary:not(.stale)'));
    await page.waitForFunction(() => {
      const img = document.getElementById('scene-img');
      return img && img.complete && img.naturalWidth > 0;
    });
  };

  // 1. s01: clean 3-dish tabletop detection
  await page.goto(url + '/#s01');
  await waitReady();
  await page.evaluate(() => document.fonts.ready);
  await shot(1800);

  // 2. s02: mutual confusion (kimchi_stew predicted as kimchi_soup)
  await page.selectOption('#pick', 's02');
  await waitReady();
  await shot(2200);

  // 3. hover & click merge simulation toggle -> flips to merged_top1_ok (+42.1%p)
  await page.hover('#btn-merge');
  await shot(350);
  await page.click('#btn-merge');
  await waitReady();
  await page.mouse.move(990, 615);
  await shot(2600);

  // 4. s06: label_suspect (GT outside Top-5, high confidence pred)
  await page.selectOption('#pick', 's06');
  await waitReady();
  await shot(2200);

  // 5. s07: conflict_quarantined (same image hash, high-IoU cross-class conflict)
  await page.selectOption('#pick', 's07');
  await waitReady();
  await shot(2400);

  fs.writeFileSync(path.join(outDir, 'frames.json'), JSON.stringify(frames, null, 1));
  const total = frames.reduce((s, f) => s + f.ms, 0);
  console.log(`${frames.length} frames, ${(total / 1000).toFixed(2)} s`);
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
