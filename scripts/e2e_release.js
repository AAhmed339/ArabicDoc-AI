// Browser check of the 2026-12-20 release acceptance items with the synthetic stand-ins in data/acceptance.
// usage: NODE_PATH=$(npm root -g) node scripts/e2e_release.js <base-url>
const { chromium } = require('playwright');
const path = require('path');
const [base] = process.argv.slice(2);
const DIR = path.join(__dirname, '..', 'data', 'acceptance');
const FILES = ['master_test.pdf', 'expenses.csv', 'contract_v1.docx', 'contract_v2.docx', 'research_a.docx', 'research_b.docx'];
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
  const { p, app } = await open(b, { width: 1440, height: 1000 }, 'en');
  await nav(app, 'Documents');
  await app.locator('input[type="file"]').first().setInputFiles(FILES.map(f => path.join(DIR, f)));
  await sleep(1500);
  await app.getByRole('button', { name: /Process files/i }).click();
  await settle(app, 3000);
  await app.waitForFunction(n => document.querySelector('section[data-testid="stSidebar"]').innerText.includes(String(n)), FILES.length, { timeout: 240000 }).catch(() => {});
  await nav(app, 'Chat');
  const t1 = await ask(app, 'In master_test.pdf, what are the contract duration, start date, end date, probation period, annual leave and notice period?');
  const want = ['Contract duration: 12 months.', 'Start date: 1 January 2027.', 'End date: 31 December 2027.', 'Probation period: 90 days.',
    'Annual leave: 24 paid days.', 'Notice period: 30 days.', 'Source: master_test.pdf, page 1'];
  (want.every(w => t1.includes(w)) && !/salary|7,500/i.test(t1.split('Source:')[0]) ? ok : fail)('acceptance: compound contract answer', t1.slice(0, 300));
  const btn = app.getByRole('button', { name: /Show in document/i }).last();
  if (await btn.count()) {
    await btn.click(); await settle(app, 2000);
    const right = await app.locator('[data-testid="stMainBlockContainer"]').innerText();
    (/master_test\.pdf/.test(right) && /(page|صفحة)\s*1\b/i.test(right) ? ok : fail)('cited page button opens master_test.pdf page 1', '');
  } else fail('cited page button present', '');
  const t2 = await ask(app, 'What is the bank account number in master_test.pdf?');
  (/could not find|not stated|does not state/i.test(t2) && !/\d{6,}/.test(t2) ? ok : fail)('acceptance: bank account declined', t2.slice(0, 200));
  const t3 = await ask(app, 'ما إجمالي التكلفة لكل مدينة مع الإجمالي العام في expenses.csv؟');
  (['20,000', '12,000', '11,000', '4,000', '47,000'].every(v => t3.replace(/(\d)(\d{3})(?!\d)/g, '$1,$2').includes(v)) && /الإجمالي العام|Grand total/.test(t3) && !/\|\s*value\s*\|/.test(t3) ? ok : fail)('acceptance: table grand total with labelled header', t3.replace(/\s+/g, ' ').slice(0, 300));
  const t4 = await ask(app, 'Riyadh total, count and average in expenses.csv');
  (/20,?000/.test(t4) && /\b4\b/.test(t4) && /5,?000/.test(t4) && /Average|المتوسط/.test(t4) ? ok : fail)('acceptance: Riyadh total, count and average', t4.replace(/\s+/g, ' ').slice(0, 300));
  await nav(app, 'Evaluation');
  const ev = await app.locator('[data-testid="stMainBlockContainer"]').innerText();
  (/Release check · \d{4}-\d{2}-\d{2} · code [0-9a-f]{7}/.test(ev) && /Not re-run on this release/.test(ev) ? ok : fail)('evaluation page: release check with date, code version and what was not re-run', '');
  await nav(app, 'Home');
  const home = await app.locator('[data-testid="stMainBlockContainer"]').innerText();
  (/not answer accuracy/.test(home) ? ok : fail)('home: MRR labelled as retrieval ranking, not answer accuracy', '');
  ((p.errs || []).length === 0 ? ok : fail)('no page errors', (p.errs || []).join(' | ').slice(0, 200));
  await b.close();
  for (const [s, w, d] of results) console.log(`${s.padEnd(4)} ${w}${d ? ' :: ' + d : ''}`);
  console.log(`${results.filter(r => r[0] === 'ok').length}/${results.length} passed`);
  process.exit(results.some(r => r[0] === 'FAIL') ? 1 : 0);
})();
