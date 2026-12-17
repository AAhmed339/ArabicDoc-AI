// Functional check of a running ArabicDoc AI (local or deployed): every page renders without an
// exception, chat answers with a citation, a table question returns the value computed independently
// (passed in as an argument), and every export button produces a valid file.
// usage: NODE_PATH=$(npm root -g) node scripts/live_check.js <base-url> <expected-riyadh-total> [lang]
const { chromium } = require('playwright');
const [base, expected, lang = 'en'] = process.argv.slice(2);
const sleep = ms => new Promise(r => setTimeout(r, ms));
const NAV = { en: ['Home', 'Documents', 'Chat with', 'Summaries', 'Data extraction', 'Contract', 'Compare', 'Table', 'Translation', 'Knowledge', 'Research', 'Reports', 'Privacy', 'Evaluation'],
              ar: ['الرئيسية', 'المستندات', 'المحادثة', 'الملخصات', 'استخراج', 'العقود', 'مقارنة', 'الجداول', 'الترجمة', 'خريطة', 'مساعد البحث', 'التقارير', 'الخصوصية', 'التقييم'] }[lang];
const results = []; const fail = (what, why) => results.push(['FAIL', what, why]); const ok = (what, why = '') => results.push(['ok', what, why]);
async function settle(p, ms = 1500) {
  await sleep(700);
  await p.waitForFunction(() => !document.querySelector('[data-testid="stStatusWidget"] button, .stSpinner, [data-testid="stSkeleton"]'), null, { timeout: 300000 }).catch(() => {});
  await sleep(ms);
}
async function nav(p, label) {
  await p.locator('section[data-testid="stSidebar"] label[data-testid="stRadioOption"]').filter({ hasText: label }).first().click();
  await settle(p, 2000);
}
async function exceptions(p) { return p.locator('[data-testid="stException"]').count(); }
function valid(fmt, buf) {
  const head = buf.subarray(0, 4).toString('latin1');
  if (fmt === 'PDF') return head === '%PDF';
  if (fmt === 'DOCX' || fmt === 'XLSX') return head.startsWith('PK');
  if (fmt === 'JSON') { try { JSON.parse(buf.toString('utf8')); return true; } catch { return false; } }
  return buf.length > 20;
}
async function exportsOn(p, page) {
  const main = p.locator('[data-testid="stMainBlockContainer"]');
  const fmts = ['PDF', 'DOCX', 'XLSX', 'JSON', 'MD'];
  for (const f of fmts) {
    const mk = main.getByRole('button', { name: f, exact: true });
    if (!(await mk.count())) continue;
    await mk.first().click(); await settle(p, 1200);
    const dl = main.getByRole('button', { name: '⬇ ' + f, exact: true });
    if (!(await dl.count())) { fail(`${page} export ${f}`, 'no download button after preparing'); continue; }
    const [d] = await Promise.all([p.waitForEvent('download', { timeout: 120000 }), dl.first().click()]);
    const fs = require('fs'); const file = await d.path(); const buf = fs.readFileSync(file);
    (valid(f, buf) ? ok : fail)(`${page} export ${f}`, `${d.suggestedFilename()} ${buf.length} bytes`);
  }
}
(async () => {
  const t0 = Date.now();
  const b = await chromium.launch();
  const ctx = await b.newContext({ viewport: { width: 1440, height: 1000 }, acceptDownloads: true });
  const p = await ctx.newPage(); const errs = []; p.on('pageerror', e => errs.push(String(e)));
  await p.goto(`${base}/?lang=${lang}`, { waitUntil: 'domcontentloaded', timeout: 180000 });
  let app = p;
  const wake = p.getByRole('button', { name: /get this app back up/i });
  if (await wake.count().catch(() => 0)) { console.log('app was asleep: pressing the wake button'); await wake.first().click(); }
  for (let i = 0; i < 200; i++) {
    const fr = p.frames().find(f => f.url().includes('/~/+/'));
    if (fr) { app = fr; break; }
    if (await p.locator('[data-testid="stMainBlockContainer"]').count()) break;
    await sleep(3000);
  }
  const P = app === p ? p : Object.assign(Object.create(app), { waitForEvent: p.waitForEvent.bind(p) });
  await app.waitForSelector('[data-testid="stMainBlockContainer"]', { timeout: 300000 });
  await settle(app, 3000); ok('app loads', `${((Date.now() - t0) / 1000).toFixed(1)} s`);
  await app.getByRole('button', { name: lang === 'ar' ? 'جرّب بالمستندات التجريبية' : 'Try the sample documents' }).first().click();
  await sleep(5000); await settle(app, 2000);
  const n = await app.locator('section[data-testid="stSidebar"]').innerText();
  (/: 14|14$/m.test(n) ? ok : fail)('14 sample documents loaded', n.split('\n').find(l => /14|Documents in|المستندات في/.test(l)) || '');
  for (const label of NAV) {
    await nav(app, label);
    const ex = await exceptions(app);
    (ex ? fail : ok)(`page ${label}`, ex ? `${ex} exception(s)` : 'renders');
    if (label === 'Chat with' || label === 'المحادثة') {
      const box = app.locator('[data-testid="stChatInput"] textarea');
      await box.fill(lang === 'ar' ? 'كم الراتب الأساسي في عقد العمل؟' : 'What is the total contract value with Bluepeak?'); await box.press('Enter');
      await sleep(3000); await settle(app, 2000);
      const txt = await app.locator('[data-testid="stMainBlockContainer"]').innerText();
      (/S1/.test(txt) && (lang === 'ar' ? /3,000/.test(txt) : /180,000/.test(txt)) ? ok : fail)('chat answer with citation', txt.split('\n').find(l => /3,000|180,000/.test(l)) || 'no expected value');
      // Latest code deployed? the contract-term rule (commit 99a8912) and the AA badge colour (commit f0c665e)
      await box.fill(lang === 'ar' ? 'كم مدة عقد العمل؟' : 'How long does the Bluepeak agreement run?'); await box.press('Enter');
      await sleep(3000); await settle(app, 2000);
      const t2 = await app.locator('[data-testid="stMainBlockContainer"]').innerText();
      ((lang === 'ar' ? t2.split('\n').some(l => /^مدة هذا العقد سنة واحدة.*\[S1\]/.test(l.trim())) : /24 months/.test(t2)) ? ok : fail)('latest code: contract term answered from the term clause', (t2.split('\n').find(l => /سنة واحدة|24 months|تجربة/.test(l)) || '').slice(0, 90));
      const css = await app.evaluate(() => [...document.querySelectorAll('style')].map(s => s.textContent).join(' '));
      (css.includes('#9C5F18') ? ok : fail)('latest code: WCAG badge colour in the page CSS', css.includes('#9C5F18') ? '#9C5F18 present' : 'missing');
    }
    if (label === 'Table' || label === 'الجداول') {
      const box = app.locator('[data-testid="stTextInput"] input').first();
      await box.fill(lang === 'ar' ? 'ما إجمالي تكلفة المصروفات في منطقة الرياض فقط؟' : 'What is the total cost in Riyadh?'); await box.press('Enter');
      await settle(app, 3000);
      const txt = await app.locator('[data-testid="stMainBlockContainer"]').innerText();
      (txt.includes(expected) ? ok : fail)('table question = independently computed total', `expected ${expected}`);
      await exportsOn(P, label);
    }
    if (['Summaries', 'Contract', 'Compare', 'Data extraction', 'Reports', 'الملخصات', 'العقود', 'مقارنة', 'استخراج', 'التقارير'].includes(label)) await exportsOn(P, label);
  }
  (errs.length ? fail : ok)('browser page errors', String(errs.length));
  await b.close();
  for (const r of results) console.log(r.join(' | '));
  console.log(`SUMMARY ${results.filter(r => r[0] === 'ok').length} ok, ${results.filter(r => r[0] === 'FAIL').length} failed, ${((Date.now() - t0) / 1000).toFixed(0)} s`);
})();
