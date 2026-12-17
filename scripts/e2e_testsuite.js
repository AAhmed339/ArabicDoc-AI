// End-to-end check in a real browser with the synthetic test files (data/testsuite): upload through the
// Documents page, ask the questions of the reported bugs in the chat, check the answers against values
// written in the generator, then check that no page overflows horizontally on phone, tablet and desktop.
// usage: NODE_PATH=$(npm root -g) node scripts/e2e_testsuite.js <base-url> [out-dir-for-screenshots]
const { chromium } = require('playwright');
const path = require('path');
const fs = require('fs');
const [base, shots] = process.argv.slice(2);
const DIR = path.join(__dirname, '..', 'data', 'testsuite');
const FILES = ['employment_offer_master.pdf', 'expenses.csv', 'supply_contract_ar_v1.pdf', 'supply_contract_ar_v2.pdf',
  'hr_policy_bilingual.docx', 'receipt_en.png'];
const sleep = ms => new Promise(r => setTimeout(r, ms));
const results = []; const ok = (w, d = '') => results.push(['ok', w, d]); const fail = (w, d = '') => results.push(['FAIL', w, d]);
async function settle(p, ms = 1500) {
  await sleep(700);
  await p.waitForFunction(() => !document.querySelector('[data-testid="stStatusWidget"] button, .stSpinner, [data-testid="stSkeleton"]'), null, { timeout: 300000 }).catch(() => {});
  await sleep(ms);
}
async function open(b, viewport, lang) {
  const ctx = await b.newContext({ viewport, deviceScaleFactor: 1 });
  const p = await ctx.newPage(); p.errs = []; p.on('pageerror', e => p.errs.push(String(e)));
  await p.goto(`${base}/?lang=${lang}`, { waitUntil: 'domcontentloaded', timeout: 180000 });
  let app = p;
  const wake = p.getByRole('button', { name: /get this app back up/i });
  if (await wake.count().catch(() => 0)) await wake.first().click();
  for (let i = 0; i < 200; i++) {
    const fr = p.frames().find(f => f.url().includes('/~/+/'));
    if (fr) { app = fr; break; }
    if (await p.locator('[data-testid="stMainBlockContainer"]').count()) break;
    await sleep(3000);
  }
  await app.waitForSelector('[data-testid="stMainBlockContainer"]', { timeout: 300000 });
  await settle(app, 2500);
  return { p, app };
}
async function nav(app, label) {
  const side = app.locator('section[data-testid="stSidebar"]');
  if (!(await side.isVisible().catch(() => false))) {  // collapsed sidebar on small screens
    const btn = app.locator('[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"] button').first();
    if (await btn.count()) { await btn.click(); await sleep(800); }
  }
  await side.locator('label[data-testid="stRadioOption"]').filter({ hasText: label }).first().click();
  await settle(app, 1500);
}
async function ask(app, q) {
  const before = await app.locator('.answer').count();
  const box = app.locator('[data-testid="stChatInput"] textarea');
  await box.fill(q); await box.press('Enter');
  await app.waitForFunction(n => document.querySelectorAll('.answer').length > n, before, { timeout: 180000 }).catch(() => {});
  await settle(app, 1500);
  const last = app.locator('[data-testid="stChatMessage"]').last();
  return last.innerText();
}
(async () => {
  const b = await chromium.launch();
  // 1) upload + chat (Arabic interface)
  const { p, app } = await open(b, { width: 1440, height: 1000 }, 'ar');
  await nav(app, 'المستندات');
  await app.locator('input[type="file"]').first().setInputFiles(FILES.map(f => path.join(DIR, f)));
  await sleep(1500);
  await app.getByRole('button', { name: 'معالجة الملفات' }).click();
  await settle(app, 3000);
  await app.waitForFunction(n => /: ?(\d+)/.test(document.querySelector('section[data-testid="stSidebar"]').innerText)
    && document.querySelector('section[data-testid="stSidebar"]').innerText.includes(String(n)), FILES.length, { timeout: 240000 }).catch(() => {});
  const side = await app.locator('section[data-testid="stSidebar"]').innerText();
  (side.includes(String(FILES.length)) ? ok : fail)('upload of the synthetic files', side.split('\n').find(l => /المستندات في/.test(l)) || '');
  await nav(app, 'المحادثة');
  const cases = [
    ['bug 1+2: named file, compound pay question', 'ما الراتب الأساسي والبدلات وإجمالي الراتب في employment_offer_master.pdf؟',
      t => ['7,500', '1,500', '500', '9,500'].every(v => t.includes(v)) && /الراتب الأساسي: 7,500/.test(t) && !/expenses\.csv/.test(t)],
    ['bug 1 without a file name: not the expense sheet', 'ما إجمالي الراتب والبدلات؟', t => t.includes('9,500') && !/مجموع المبلغ|SUM\(/.test(t)],
    ['bug 3: Arabic question, English source: Arabic lead + quote + translation', 'كم إجمالي الراتب الشهري للموظف عمر الحربي؟',
      t => /إجمالي الراتب: 9,500/.test(t) && /bank account\./.test(t) && /ترجمة آلية/.test(t)],
    ['bug 4: the quote is the whole sentence', 'What are the salary and allowances in employment_offer_master.pdf?',
      t => /Employee's bank account\./.test(t) && /Total salary: 9,500 SAR/.test(t)],
    ['table question names the sheet', 'ما مجموع المبلغ لفئة بدلات في expenses.csv؟', t => /25,400|25400/.test(t)],
    ['conflict between versions', 'ما مدة عقد التوريد مع مؤسسة المدار؟', t => /تعارض|conflict/i.test(t)],
    ['unknown person is not answered', 'كم راتب خالد العتيبي؟', t => !/9,500|7,500/.test(t)],
  ];
  for (const [name, q, check] of cases) {
    const t = await ask(app, q);
    (check(t) ? ok : fail)(name, t.replace(/\s+/g, ' ').slice(0, 240));
  }
  if (shots) await p.screenshot({ path: path.join(shots, 'e2e_chat_ar.png'), fullPage: false });
  (p.errs.length ? fail : ok)('no page errors (desktop)', p.errs.slice(0, 2).join(' | '));
  await p.context().close();
  // 2) layout: no horizontal overflow on phone, tablet and desktop
  const views = { phone: { width: 390, height: 844 }, tablet: { width: 820, height: 1180 }, desktop: { width: 1440, height: 1000 } };
  const pages = { ar: ['الرئيسية', 'المحادثة', 'العقود', 'الجداول', 'التقارير'], en: ['Home', 'Chat with', 'Contract', 'Table', 'Reports'] };
  for (const [vn, vp] of Object.entries(views)) {
    for (const lang of ['ar', 'en']) {
      const { p: q, app: a } = await open(b, vp, lang);
      await a.getByRole('button', { name: lang === 'ar' ? 'جرّب بالمستندات التجريبية' : 'Try the sample documents' }).first().click().catch(() => {});
      await sleep(4000); await settle(a, 1500);
      const bad = [];
      for (const label of pages[lang]) {
        await nav(a, label);
        if (vp.width < 900) {  // close the sidebar overlay before measuring the page
          const close = a.locator('[data-testid="stSidebarCollapseButton"] button, [data-testid="stSidebarCollapseButton"]').first();
          if (await close.isVisible().catch(() => false)) { await close.click(); await sleep(600); }
        }
        const o = await a.evaluate(() => {
          const m = document.querySelector('[data-testid="stMainBlockContainer"]');
          return { doc: document.documentElement.scrollWidth - window.innerWidth, main: m ? m.scrollWidth - m.clientWidth : 0 };
        });
        if (o.doc > 2 || o.main > 2) bad.push(`${label}: +${Math.max(o.doc, o.main)}px`);
        if (shots && label === pages[lang][1]) await q.screenshot({ path: path.join(shots, `layout_${vn}_${lang}.png`) });
      }
      (bad.length ? fail : ok)(`${vn} ${lang}: no horizontal overflow`, bad.join('; '));
      (q.errs.length ? fail : ok)(`${vn} ${lang}: no page errors`, q.errs.slice(0, 2).join(' | '));
      await q.context().close();
    }
  }
  await b.close();
  for (const r of results) console.log(r.join(' | '));
  const nf = results.filter(r => r[0] === 'FAIL').length;
  console.log(`${results.length - nf}/${results.length} passed`);
  if (shots) fs.writeFileSync(path.join(shots, 'e2e_results.json'), JSON.stringify(results, null, 1));
  process.exit(nf ? 1 : 0);
})();
