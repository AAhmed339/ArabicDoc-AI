"""Data analysis for XLSX / CSV files and extracted tables.

Numbers are computed, never generated: a question in Arabic or English is parsed into an explicit
plan (operation, measure column, group column, filters, top-N), the plan is executed with pandas,
and the same plan is compiled to SQL and executed independently with DuckDB. The answer is shown
only with the plan, the SQL and a "both engines agree" check, so it can be verified.

Custom SQL is read-only: DuckDB runs with external file access disabled and the configuration
locked, and only single SELECT statements over the registered table are accepted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .extract import ascii_digits
from .text import normalize_arabic

# ------------------------------------------------------------------ profiling


def coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    """Convert text columns that are really numbers (incl. Arabic digits, thousands separators) or dates."""
    out = df.copy()
    for c in out.columns:
        s = out[c]
        if s.dtype == object:
            txt = s.dropna().astype(str).map(lambda v: ascii_digits(v).replace(",", "").replace("،", "").strip())
            if len(txt) and txt.str.fullmatch(r"-?\d+(?:\.\d+)?%?").mean() > 0.9:
                out[c] = pd.to_numeric(s.astype(str).map(lambda v: ascii_digits(v).replace(",", "").replace("%", "")),
                                       errors="coerce")
                continue
            if len(txt) and txt.str.match(r"^\d{4}-\d{1,2}-\d{1,2}|^\d{1,2}/\d{1,2}/\d{4}").mean() > 0.9:
                out[c] = pd.to_datetime(s, errors="coerce", dayfirst=not txt.iloc[0][:4].isdigit())
    return out


def profile(df: pd.DataFrame) -> dict:
    df = coerce_types(df)
    n = len(df)
    cols = []
    for c in df.columns:
        s = df[c]
        info = {"column": str(c), "dtype": str(s.dtype), "missing": int(s.isna().sum()),
                "missing_pct": round(100 * s.isna().mean(), 1) if n else 0.0, "unique": int(s.nunique(dropna=True))}
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            d = s.describe()
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            outl = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()) if iqr > 0 else 0
            info.update({"kind": "numeric", "mean": _r(d.get("mean")), "std": _r(d.get("std")), "min": _r(d.get("min")),
                         "median": _r(s.median()), "max": _r(d.get("max")), "sum": _r(s.sum()), "outliers_iqr": outl})
        elif pd.api.types.is_datetime64_any_dtype(s):
            info.update({"kind": "date", "min": str(s.min())[:10], "max": str(s.max())[:10]})
        else:
            top = s.astype(str).value_counts().head(3)
            info.update({"kind": "category" if info["unique"] <= max(20, n * 0.5) else "text",
                         "top": [f"{k} ({v})" for k, v in top.items()]})
        cols.append(info)
    dups = int(df.duplicated().sum())
    completeness = 1 - (df.isna().sum().sum() / max(1, df.size))
    quality = round(100 * (0.7 * completeness + 0.3 * (1 - dups / max(1, n))), 1)
    return {"rows": n, "columns": df.shape[1], "duplicate_rows": dups, "completeness_pct": round(100 * completeness, 1),
            "quality_score": quality, "column_profiles": cols}


def _r(v) -> float | None:
    try:
        return None if v is None or pd.isna(v) else round(float(v), 4)
    except (TypeError, ValueError):
        return None


# ------------------------------------------------------------------ question -> plan
OPS = [
    ("sum", ["sum", "total", "إجمالي", "اجمالي", "مجموع", "جمع", "مجموعه"]),
    ("mean", ["average", "mean", "avg", "متوسط", "معدل"]),
    ("median", ["median", "وسيط"]),
    ("max", ["maximum", "max", "highest", "largest", "biggest", "most", "أعلى", "اعلى", "أكبر", "اكبر", "أكثر", "اكثر", "الأعلى", "الاعلى", "الأكبر"]),
    ("min", ["minimum", "min", "lowest", "smallest", "least", "أقل", "اقل", "أدنى", "ادنى", "أصغر", "اصغر", "الأقل"]),
    ("count", ["count", "how many", "number of", "عدد", "كم"]),
    ("nunique", ["distinct", "unique", "different", "المختلفة", "فريدة", "مختلفة"]),
    ("trend", ["trend", "over time", "monthly", "per month", "by month", "اتجاه", "عبر الزمن", "شهري", "شهريا", "حسب الشهر"]),
]
_GROUP_RX = re.compile(r"\b(?:by|per|for each|across|grouped by)\s+(.+?)(?:\?|$|,| where | with | in )|(?:لكل|حسب|بحسب|على مستوى|موزع(?:ة|ا)? على)\s+(.+?)(?:\؟|\?|$|،|,| في | حيث )", re.I)
_TOP_RX = re.compile(r"\b(?:top|first|bottom)\s+(\d+)|(?:أعلى|اعلى|أكبر|اكبر|أكثر|اكثر|أقل|اقل|أفضل|افضل)\s+(\d+)", re.I)


# Column header for each operation's result: (Arabic, English).
OP_LABELS = {"sum": ("الإجمالي", "Total"), "mean": ("المتوسط", "Average"), "median": ("الوسيط", "Median"),
             "max": ("الأعلى", "Maximum"), "min": ("الأدنى", "Minimum"), "count": ("العدد", "Count"),
             "nunique": ("عدد القيم المختلفة", "Distinct values"), "trend": ("الإجمالي", "Total")}
# Requests no single table operation answers; named back to the user instead of silently ignored.
_UNSUPPORTED = [
    ("percentage share", r"\b(?:percent(?:age)?|share|proportion)\b|نسبة|النسبة|حصة"),
    ("growth / change rate", r"\b(?:growth|increase rate|change rate)\b|نمو|معدل التغير"),
    ("forecast", r"\b(?:forecast|predict(?:ion)?|projection)\b|توقع|تنبؤ"),
    ("standard deviation / variance", r"\b(?:std|standard deviation|variance)\b|الانحراف المعياري|التباين"),
    ("correlation", r"\bcorrelat\w*|ارتباط|علاقة بين"),
]
_GRAND_RX = re.compile(r"\b(?:grand total|overall|in total|altogether|and the total|and total|total of all)\b"
                       r"|الإجمالي العام|الاجمالي العام|المجموع الكلي|الإجمالي الكلي|الاجمالي الكلي|و\s*الإجمالي|و\s*الاجمالي|و\s*المجموع", re.I)


def _op_positions(q: str) -> list[tuple[int, str]]:
    """(position, op) of every operation word in the question; Arabic و/ب/ل prefixes allowed."""
    qn = _norm(q)
    found: dict[str, int] = {}
    for name, words in OPS:
        for w in words:
            m = re.search(rf"(?<!\w)(?:و|ب|ل|ف)?{re.escape(_norm(w))}(?!\w)", qn)
            if m and (name not in found or m.start() < found[name]):
                found[name] = m.start()
    return sorted((p, n) for n, p in found.items())


@dataclass
class Plan:
    op: str
    measure: str | None = None
    group: str | None = None
    filters: list[tuple[str, str]] = field(default_factory=list)
    top: int | None = None
    ascending: bool = False
    date_col: str | None = None
    assumed_measure: bool = False  # the column was not named in the question (only one numeric column)
    ops: list[str] = field(default_factory=list)  # every operation asked, in question order ("total, count and average")
    grand_total: bool = False  # a grouped total/count also asked for its overall total
    unsupported: list[str] = field(default_factory=list)  # parts of the question no table operation covers

    def describe(self, lang: str = "en") -> str:
        ops = self.ops if len(self.ops) > 1 else [self.op]
        if lang == "ar":
            parts = ["العمليات: " + "، ".join(OP_LABELS[o][0] for o in ops) if len(ops) > 1 else f"العملية: {self.op}"]
            if self.grand_total:
                parts.append("مع الإجمالي العام")
            if self.measure:
                parts.append(f"العمود: {self.measure}" + (" (مفترض، لم يُذكر في السؤال)" if self.assumed_measure else ""))
            if self.group:
                parts.append(f"التجميع حسب: {self.group}")
            for c, v in self.filters:
                parts.append(f"تصفية: {c} = {v}")
            if self.top:
                parts.append(f"أعلى {self.top}")
            return " · ".join(parts)
        parts = ["operations: " + ", ".join(OP_LABELS[o][1].lower() for o in ops) if len(ops) > 1 else f"operation: {self.op}"]
        if self.grand_total:
            parts.append("with the grand total")
        if self.measure:
            parts.append(f"column: {self.measure}" + (" (assumed, not named in the question)" if self.assumed_measure else ""))
        if self.group:
            parts.append(f"group by: {self.group}")
        for c, v in self.filters:
            parts.append(f"filter: {c} = {v}")
        if self.top:
            parts.append(f"top {self.top}")
        return " · ".join(parts)


def _norm(s: str) -> str:
    return re.sub(r"[\s_\-]+", " ", normalize_arabic(ascii_digits(str(s).lower()))).strip()


def _strip_al(w: str) -> str:
    return w[2:] if w.startswith("ال") and len(w) > 4 else w


def _match_column(fragment: str, columns: list[str], prefer: str | None = None) -> str | None:
    """Best column for a phrase: exact/contained name, then shared words, then fuzzy ratio."""
    f = _norm(fragment)
    fw = {_stem(w) for w in f.split()}
    best, best_s = None, 0.0
    for c in columns:
        cn = _norm(c)
        cw = {_stem(w) for w in cn.split()}
        if not cn:
            continue
        if re.search(rf"(?<!\w){re.escape(cn)}(?!\w)", f):
            s = 100 + len(cn)
        elif cw and cw <= fw:
            s = 90 + len(cn)
        elif cw & fw:
            s = 50 * len(cw & fw) / len(cw)
        else:
            try:
                from rapidfuzz import fuzz

                r = max((fuzz.ratio(cn, w) for w in f.split()), default=0)
                s = r * 0.6 if r >= 80 else 0  # only near-identical spellings (typos, ال)
            except ImportError:  # pragma: no cover
                s = 0
        if prefer == "numeric":
            s += 1
        if s > best_s:
            best, best_s = c, s
    return best if best_s >= 30 else None


def parse_question(q: str, df: pd.DataFrame) -> Plan:
    qn = _norm(q)
    raw = q.lower()
    cols = [str(c) for c in df.columns]
    num_cols = [c for c in cols if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
    date_cols = [c for c in cols if pd.api.types.is_datetime64_any_dtype(df[c])]
    cat_cols = [c for c in cols if c not in num_cols and c not in date_cols]

    op = None
    for name, words in OPS:
        if any(re.search(rf"(?<!\w){re.escape(_norm(w))}(?!\w)", qn) or (" " in w and w in raw) for w in words):
            op = name
            break
    plan = Plan(op or "sum")
    pos = [n for _, n in _op_positions(q) if n != "trend"]
    if len(pos) > 1:
        # "كم" (how much / how many) is a count only when no other operation is asked.
        if "count" in pos and not re.search(r"(?<!\w)(?:و)?عدد|count|how many|number of", qn + " " + raw):
            pos.remove("count")
        # "most"/"أكثر" in "the most expensive" ranks; it is not a max column when other ops are asked.
        if len(pos) > 1:
            plan.ops = pos
            plan.op = pos[0]
    plan.unsupported = [name for name, rx in _UNSUPPORTED if re.search(rx, q, re.I)]
    m = _TOP_RX.search(q)
    if m:
        plan.top = int(m.group(1) or m.group(2))
        plan.ascending = bool(re.search(r"bottom|أقل|اقل|lowest", q, re.I))
        # "top 5 X by Y" ranks by the total; the ranking word is not a max/min request.
        rest_q = _norm(q.replace(m.group(0), " "))
        if plan.op in ("max", "min") and not any(_norm(w) in rest_q.split() for name, ws in OPS[3:5] for w in ws):
            plan.op = "sum"
    # Filters: cell values of categorical columns named as whole words (prefixes ال/في/ب/ل/و stripped).
    for c, vals in mentioned_values(q, df, cap=500).items():
        if c in cat_cols:
            plan.filters.append((c, max(vals, key=len)))
    gm = _GROUP_RX.search(q)
    if gm:
        plan.group = _match_column(gm.group(1) or gm.group(2), [c for c in cat_cols + date_cols if c not in dict(plan.filters)])
    if plan.op == "trend":
        plan.date_col = date_cols[0] if date_cols else None
    # Measure: a numeric column named in the question (not the group column).
    rest = qn
    if plan.group:
        rest = rest.replace(_norm(plan.group), " ")
    plan.measure = _match_column(rest, num_cols, "numeric") if num_cols else None
    if plan.op in ("count",) and not plan.group and not plan.measure:
        plan.measure = None
    if plan.op in ("sum", "mean", "median", "max", "min", "trend") and plan.measure is None and num_cols:
        plan.measure = num_cols[0] if len(num_cols) == 1 else None
        plan.assumed_measure = plan.measure is not None
    if plan.top and not plan.group and cat_cols:
        plan.group = _match_column(qn, [c for c in cat_cols if c not in dict(plan.filters)]) or cat_cols[0]
    if plan.op == "nunique" and not plan.measure:
        plan.measure = _match_column(qn, cols)
    if plan.ops and plan.top:
        plan.ops = []  # "top 5 by total" ranks by one operation
    if plan.group and any(o in ("sum", "count") for o in (plan.ops or [plan.op])) and _GRAND_RX.search(q):
        plan.grand_total = True
    if plan.ops and not plan.measure and num_cols:
        plan.measure = num_cols[0] if len(num_cols) == 1 else None
        plan.assumed_measure = plan.measure is not None
    return plan


# ------------------------------------------------------------------ execution
@dataclass
class DataAnswer:
    plan: Plan
    value: object  # scalar or DataFrame
    sql: str
    pandas_code: str
    verified: bool
    chart: str | None = None  # bar | line | None
    error: str | None = None
    issues: list[str] = field(default_factory=list)  # plan-validation warnings (see validate)
    total: dict | None = None  # grand total per operation column, when asked (plan.grand_total)

    def display(self, lang: str = "en"):
        """The result with readable headers: "value" (or each op column) becomes the operation's label
        in ``lang``, with the measure column named; a grand-total row is appended when asked."""
        v = self.value
        if not isinstance(v, pd.DataFrame):
            return v
        i = 0 if lang == "ar" else 1
        m = self.plan.measure
        def lab(op: str) -> str:
            base = OP_LABELS.get(op, (op, op))[i]
            return f"{base} ({m})" if m and op not in ("count",) else base
        ren = {"value": lab(self.plan.op)} | {o: lab(o) for o in self.plan.ops if o in v.columns}
        if "month" in v.columns:
            ren["month"] = "الشهر" if lang == "ar" else "Month"
        out = v.rename(columns=ren)
        if self.total and self.plan.group:
            row = {self.plan.group: "الإجمالي العام" if lang == "ar" else "Grand total"}
            row |= {ren.get(k, k): val for k, val in self.total.items()}
            out = pd.concat([out, pd.DataFrame([row])], ignore_index=True)
        return out


def _qi(c: str) -> str:
    return '"' + c.replace('"', '""') + '"'


def _ql(v: str) -> str:
    return "'" + str(v).replace("'", "''") + "'"


AGG_SQL = {"sum": "SUM", "mean": "AVG", "median": "MEDIAN", "max": "MAX", "min": "MIN", "count": "COUNT", "nunique": "COUNT(DISTINCT"}


def to_sql(plan: Plan, table: str = "t") -> str:
    where = " AND ".join(f"CAST({_qi(c)} AS VARCHAR) = {_ql(v)}" for c, v in plan.filters)
    where = f" WHERE {where}" if where else ""
    if plan.op == "trend" and plan.date_col:
        agg = f"SUM({_qi(plan.measure)})" if plan.measure else "COUNT(*)"
        # identifiers go through _qi and literals through _ql; the SQL runs in the DuckDB sandbox
        return (f"SELECT strftime(date_trunc('month', {_qi(plan.date_col)}), '%Y-%m') AS month, {agg} AS value "  # noqa: S608
                f"FROM {table}{where} GROUP BY 1 ORDER BY 1")
    if plan.op == "count":
        agg = "COUNT(*)" if not plan.measure else f"COUNT({_qi(plan.measure)})"
    elif plan.op == "nunique":
        agg = f"COUNT(DISTINCT {_qi(plan.measure)})"
    else:
        agg = f"{AGG_SQL[plan.op]}({_qi(plan.measure)})"
    if plan.group:
        order = "ASC" if plan.ascending else "DESC"
        lim = f" LIMIT {plan.top}" if plan.top else ""
        return (f"SELECT {_qi(plan.group)} AS {_qi(plan.group)}, {agg} AS value FROM {table}{where} "  # noqa: S608
                f"GROUP BY 1 ORDER BY value {order}, 1{lim}")
    return f"SELECT {agg} AS value FROM {table}{where}"  # noqa: S608


def _pandas(plan: Plan, df: pd.DataFrame) -> tuple[object, str]:
    code = ["d = df"]
    d = df
    for c, v in plan.filters:
        d = d[d[c].astype(str) == v]
        code.append(f"d = d[d[{c!r}].astype(str) == {v!r}]")
    if plan.op == "trend" and plan.date_col:
        key = d[plan.date_col].dt.to_period("M").astype(str)
        s = d.groupby(key)[plan.measure].sum() if plan.measure else d.groupby(key).size()
        code.append(f"d.groupby(d[{plan.date_col!r}].dt.to_period('M'))" + (f"[{plan.measure!r}].sum()" if plan.measure else ".size()"))
        res = s.sort_index().reset_index()
        res.columns = ["month", "value"]
        return res, "\n".join(code)
    if plan.group:
        g = d.groupby(plan.group, dropna=True)
        if plan.op == "count":
            s = g[plan.measure].count() if plan.measure else g.size()
        elif plan.op == "nunique":
            s = g[plan.measure].nunique()
        else:
            s = getattr(g[plan.measure], plan.op)()
        s = s.reset_index(name="value")
        s = s.sort_values(["value", plan.group], ascending=[plan.ascending, True])
        if plan.top:
            s = s.head(plan.top)
        code.append(f"d.groupby({plan.group!r})" + (f"[{plan.measure!r}]" if plan.measure else "") + f".{plan.op if plan.op != 'count' or plan.measure else 'size'}()")
        return s.reset_index(drop=True), "\n".join(code)
    if plan.op == "count":
        v = int(d[plan.measure].count()) if plan.measure else int(len(d))
    elif plan.op == "nunique":
        v = int(d[plan.measure].nunique())
    else:
        v = getattr(d[plan.measure], plan.op)()
        v = float(v) if v is not None and not pd.isna(v) else None
    code.append("len(d)" if plan.op == "count" and not plan.measure else f"d[{plan.measure!r}].{plan.op}()")
    return v, "\n".join(code)


def sandbox():
    import duckdb

    con = duckdb.connect(config={"enable_external_access": False, "autoload_known_extensions": False,
                                 "autoinstall_known_extensions": False})
    return con


def run_sql(sql: str, df: pd.DataFrame, table: str = "t") -> pd.DataFrame:
    """Run one read-only SELECT over ``df`` registered as ``table`` in a locked DuckDB sandbox."""
    stmt = sql.strip().rstrip(";")
    if ";" in stmt or not re.match(r"(?is)^\s*(select|with)\b", stmt):
        raise ValueError("Only a single SELECT statement is allowed.")
    if re.search(r"(?i)\b(attach|copy|install|load|pragma|export|import|create|insert|update|delete|drop|alter|set|call)\b", stmt):
        raise ValueError("This statement type is not allowed.")
    con = sandbox()
    try:
        con.register(table, df)
        con.execute("SET lock_configuration = true")
        return con.execute(stmt).fetchdf()
    finally:
        con.close()


def _same(a, b) -> bool:
    if isinstance(a, pd.DataFrame):
        if not isinstance(b, pd.DataFrame) or len(a) != len(b):
            return False
        va = pd.to_numeric(a["value"], errors="coerce").fillna(0).to_numpy(dtype=float)
        vb = pd.to_numeric(b["value"], errors="coerce").fillna(0).to_numpy(dtype=float)
        return bool(np.allclose(va, vb, rtol=1e-9, atol=1e-6))
    try:
        return a is None and b is None or bool(np.isclose(float(a), float(b), rtol=1e-9, atol=1e-6))
    except (TypeError, ValueError):
        return False


def answer(q: str, df: pd.DataFrame) -> DataAnswer:
    df = coerce_types(df)
    q = expand_question(q)
    plan = parse_question(q, df)
    needs_measure = plan.op in ("sum", "mean", "median", "max", "min") or (plan.op == "nunique")
    if needs_measure and not plan.measure:
        return DataAnswer(plan, None, "", "", False, error="measure")
    if plan.op == "trend" and not plan.date_col:
        return DataAnswer(plan, None, "", "", False, error="no_date")
    if plan.ops:
        return _multi(plan, q, df)
    value, code = _pandas(plan, df)
    sql = to_sql(plan)
    try:
        dres = run_sql(sql, df)
        dval = dres if (plan.group or plan.op == "trend") else dres["value"].iloc[0]
        if isinstance(dval, pd.DataFrame) and plan.group:
            dval = dval.rename(columns={plan.group: plan.group})
        verified = _same(value, dval)
    except Exception as exc:  # report, never hide
        return DataAnswer(plan, value, sql, code, False, error=f"sql: {exc}")
    chart = "line" if plan.op == "trend" else ("bar" if isinstance(value, pd.DataFrame) else None)
    total = _grand_total(plan, df, [plan.op]) if plan.grand_total else None
    return DataAnswer(plan, value, sql, code, verified, chart, issues=validate(plan, q, df), total=total)


def _grand_total(plan: Plan, df: pd.DataFrame, ops: list[str]) -> dict:
    """Overall total (sum) or row count (count) of the filtered rows, for each grouped sum/count column."""
    d = df
    for c, v in plan.filters:
        d = d[d[c].astype(str) == v]
    key = "value" if not plan.ops else None
    out = {}
    for o in ops:
        if o == "sum" and plan.measure:
            out[key or o] = float(d[plan.measure].sum())
        elif o == "count":
            out[key or o] = int(len(d))
    return out


def _multi(plan: Plan, q: str, df: pd.DataFrame) -> DataAnswer:
    """Several operations over the same rows ("Riyadh total, count and average"): each op runs as its own
    plan through pandas and DuckDB; the answer is verified only if every op agrees."""
    from dataclasses import replace

    cols, sqls, codes, ok = {}, [], [], True
    needs = ("sum", "mean", "median", "max", "min", "nunique")
    ops = [o for o in plan.ops if not (o in needs and not plan.measure)]
    if not ops:
        return DataAnswer(plan, None, "", "", False, error="measure")
    for o in ops:
        p = replace(plan, op=o, ops=[], measure=None if o == "count" else plan.measure)
        v, code = _pandas(p, df)
        sql = to_sql(p)
        try:
            dres = run_sql(sql, df)
            ok &= _same(v, dres if p.group else dres["value"].iloc[0])
        except Exception as exc:  # report, never hide
            return DataAnswer(plan, None, sql, code, False, error=f"sql: {exc}")
        cols[o] = v
        sqls.append(sql)
        codes.append(code)
    if plan.group:
        first = cols[ops[0]][[plan.group]]
        value = first.copy()
        for o in ops:
            value[o] = value[plan.group].map(dict(zip(cols[o][plan.group], cols[o]["value"], strict=False)))
    else:
        value = pd.DataFrame([{o: cols[o] for o in ops}])
    issues = validate(plan, q, df)
    if len(ops) < len(plan.ops):
        issues.append("operations " + ", ".join(o for o in plan.ops if o not in ops) + " need a numeric column; none was named")
    total = _grand_total(plan, df, ops) if plan.grand_total else None
    return DataAnswer(plan, value, ";\n".join(sqls), "\n# --\n".join(codes), ok, "bar" if plan.group else None,
                      issues=issues, total=total)


def _stem(w: str) -> str:
    """Strip Arabic conjunction/preposition + article prefixes (و، ب، ل، ف، ك، ال، لل) from one word."""
    if w.startswith("و") and len(w) > 4:
        w = w[1:]
    for p in ("بال", "فال", "كال", "وال", "لل", "ال"):
        if w.startswith(p) and len(w) - len(p) >= 3:
            return w[len(p):]
    return w


def _tokens(s: str) -> set[str]:
    return {_stem(w) for w in re.findall(r"\w+", _norm(s)) if len(w) > 1}


# English words of common business columns / Saudi place names -> the Arabic spelling, so an English
# question over an Arabic sheet can still name its columns and values (appended for matching only).
_GLOSSARY = {
    "cost": "التكلفة", "costs": "التكلفة", "expense": "المصروفات", "expenses": "المصروفات", "spend": "المصروف",
    "region": "المنطقة", "regions": "المنطقة", "area": "المنطقة", "city": "المدينة", "department": "القسم",
    "departments": "القسم", "item": "البند", "items": "البند", "status": "الحالة", "date": "التاريخ",
    "budget": "الميزانية", "project": "المشروع", "projects": "المشروع", "sales": "المبيعات",
    "revenue": "الإيرادات", "quantity": "الكمية", "price": "السعر", "amount": "المبلغ", "salary": "الراتب",
    "employee": "الموظف", "employees": "الموظف", "customer": "العميل", "product": "المنتج", "branch": "الفرع",
    "progress": "نسبة الإنجاز", "completion": "نسبة الإنجاز", "month": "الشهر",
    "riyadh": "الرياض", "jeddah": "جدة", "jiddah": "جدة", "dammam": "الدمام", "abha": "أبها", "makkah": "مكة",
    "mecca": "مكة", "madinah": "المدينة", "medina": "المدينة", "khobar": "الخبر", "tabuk": "تبوك",
    "taif": "الطائف", "qassim": "القصيم", "hail": "حائل", "jazan": "جازان", "najran": "نجران",
}


def expand_question(q: str) -> str:
    """Append Arabic equivalents of known English business words (matching only, never shown)."""
    extra = [_GLOSSARY[w] for w in re.findall(r"[a-z]+", q.lower()) if w in _GLOSSARY]
    return q + (" " + " ".join(dict.fromkeys(extra)) if extra else "")


def mentioned_values(q: str, df: pd.DataFrame, cap: int = 300) -> dict[str, list[str]]:
    """Cell values of text columns that the question names as whole words (after prefix stripping)."""
    qt = _tokens(expand_question(q))
    qnum = set(re.findall(r"\d+", _norm(q)))
    out: dict[str, list[str]] = {}
    for c in df.columns[:30]:
        if df[c].dtype != object:
            continue
        for v in df[c].dropna().astype(str).unique()[:cap]:
            vt = _tokens(v)
            # Every number in the value must be in the question too: "بدلات 1" is not named by "البدلات".
            if vt and len(_norm(v)) > 2 and vt <= qt and set(re.findall(r"\d+", _norm(v))) <= qnum:
                out.setdefault(str(c), []).append(v)
    return out


def named_columns(q: str, df: pd.DataFrame) -> list[str]:
    """Columns the question names as whole words."""
    qt = _tokens(expand_question(q))
    return [str(c) for c in df.columns if (ct := _tokens(str(c))) and len(_norm(str(c))) > 1 and ct <= qt]


def relevance(q: str, df: pd.DataFrame, name: str = "") -> int:
    """Evidence that the question is about ``df``: column names named as whole words (3 each), text
    columns whose values it names (2 per column) and the sheet name (2). Whole-word matching with
    Arabic prefix stripping: "المصروف" does not match "المصروفات", "تكلفة" matches "التكلفة"."""
    qt = _tokens(expand_question(q))
    score = 0
    for c in df.columns:
        ct = _tokens(str(c))
        if ct and len(_norm(str(c))) > 1 and ct <= qt:
            score += 3
    score += 2 * len(mentioned_values(q, df))
    nt = _tokens(name) if name else set()
    if nt and nt <= qt:
        score += 2
    return score


def validate(plan: Plan, q: str, df: pd.DataFrame) -> list[str]:
    """Problems with a plan that make its number untrustworthy even if pandas and DuckDB agree."""
    issues = []
    used = {c for c, _ in plan.filters}
    for c, vals in mentioned_values(q, df).items():
        if c not in used and c != plan.group:
            issues.append(f"value '{vals[0]}' of column '{c}' is named in the question but not applied as a filter")
    if plan.assumed_measure:
        issues.append(f"column '{plan.measure}' was assumed (the question names no numeric column)")
    for u in plan.unsupported:
        issues.append(f"this part of the question was not executed (no table operation for it): {u}")
    return issues


def best_frame(q: str, frames: dict) -> str:
    return max(frames, key=lambda k: relevance(q, frames[k], str(k[-1] if isinstance(k, tuple) else k)))


def answer_best(q: str, frames: dict):
    """One entry point for the Tables page and the chat: pick the sheet, answer, validate the plan.
    Returns (key, DataAnswer). Sheets are tried by relevance; a sheet whose plan validates cleanly
    wins over a higher-scoring one whose plan ignores a named value or errors."""
    def nm(k):
        return str(k[-1] if isinstance(k, tuple) else k)

    order = sorted(frames, key=lambda k: relevance(q, frames[k], nm(k)), reverse=True)
    first = None
    for k in order[:4]:
        a = answer(q, frames[k])
        if first is None:
            first = (k, a)
        if not a.error and not a.issues:
            return k, a
    return first


def suggested_questions(df: pd.DataFrame, lang: str = "en") -> list[str]:
    df = coerce_types(df)
    nums = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
    cats = [c for c in df.columns if df[c].dtype == object and 1 < df[c].nunique() <= 50]
    dates = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    out = []
    if nums:
        out.append(f"إجمالي {nums[0]}" if lang == "ar" else f"total {nums[0]}")
    if nums and cats:
        out.append(f"متوسط {nums[0]} حسب {cats[0]}" if lang == "ar" else f"average {nums[0]} by {cats[0]}")
        out.append(f"أعلى 5 {cats[0]} حسب {nums[0]}" if lang == "ar" else f"top 5 {cats[0]} by {nums[0]}")
    if cats:
        out.append(f"عدد السجلات لكل {cats[0]}" if lang == "ar" else f"count by {cats[0]}")
    if dates and nums:
        out.append(f"اتجاه {nums[0]} الشهري" if lang == "ar" else f"monthly trend of {nums[0]}")
    return out
