"""Giao diện Streamlit. Chạy: python -m streamlit run app.py"""
import html
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from predictor import MODEL_INFO, Predictor  # noqa: E402

METRICS_FILE = ROOT / "models" / "metrics.json"

st.set_page_config(
    page_title="TruthLens AI",
    page_icon="◉",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
:root { --bg:#161616; --side:#121212; --card:#1b1b1b; --hover:#242424; --line:#2a2a2a;
        --ink:#ededed; --muted:#8b8b8b; --dim:#6b6b6b;
        --ok:#4cc38a; --bad:#f2727f; --gold:#e5b341; }
.stApp, .stApp input, .stApp textarea, .stApp button { font-family:'Inter','Segoe UI',system-ui,sans-serif; }
.stApp { background:var(--bg); color:var(--ink); }
[data-testid="stHeader"] { background:transparent; }
.block-container { max-width:1240px; padding-top:2.2rem; padding-bottom:3rem; }
[data-testid="stSidebar"] { background:var(--side); border-right:1px solid var(--line); }
h1, h2, h3, h4, h5 { color:var(--ink) !important; font-weight:600 !important; letter-spacing:-.01em; }
label, [data-testid="stWidgetLabel"] p { color:var(--muted) !important; font-size:.84rem !important; }
[data-testid="stCaptionContainer"], .stCaption { color:var(--muted) !important; }
hr { border-color:var(--line) !important; }

.hero { padding:.2rem 0 1.4rem; margin-bottom:.4rem; }
.hero h1 { color:var(--ink); font-size:2.4rem; font-weight:600; margin:0 0 .4rem; letter-spacing:-.03em; }
.hero h1 span { color:var(--dim); }
.hero p { color:var(--muted); max-width:640px; margin:0; font-size:.98rem; }

.glass { border:1px solid var(--line); border-radius:12px; padding:1.15rem; background:var(--card); }
.verdict { border-radius:12px; padding:1.2rem 1.25rem; min-height:142px; border:1px solid var(--line); background:var(--card); }
.verdict.real { --accent:var(--ok); }
.verdict.fake { --accent:var(--bad); }
.verdict .label { font-size:.84rem; color:var(--muted); font-weight:500; }
.verdict .value { font-size:2.1rem; color:var(--ink); font-weight:600; margin:.3rem 0 .15rem; letter-spacing:-.02em; }
.verdict .value:before { content:""; display:inline-block; width:.55rem; height:.55rem; border-radius:50%;
                         background:var(--accent); margin-right:.7rem; vertical-align:.18em; }
.verdict .sub { color:var(--muted); font-size:.9rem; }

.ring { width:142px; height:142px; border-radius:50%; display:grid; place-items:center; margin:auto;
        background:conic-gradient(var(--ring) calc(var(--score)*1%), rgba(255,255,255,.08) 0); position:relative; }
.ring:before { content:""; position:absolute; inset:10px; border-radius:50%; background:var(--bg); }
.ring-inner { position:relative; text-align:center; color:var(--ink); line-height:1; }
.ring-score { font-size:1.65rem; font-weight:600; }
.ring-caption { font-size:.76rem; color:var(--muted); margin-top:.4rem; }

.model-card { border:1px solid var(--line); border-radius:12px; padding:1rem; background:var(--card);
              min-height:158px; margin-bottom:1rem; }
.model-name { color:var(--ink); font-weight:600; font-size:.95rem; }
.model-meta { color:var(--muted); font-size:.82rem; margin-top:.2rem; }
.pill { display:inline-block; padding:.2rem .55rem; border-radius:999px; font-size:.74rem; font-weight:600; }
.pill-real { color:var(--ok); background:rgba(76,195,138,.12); }
.pill-fake { color:var(--bad); background:rgba(242,114,127,.12); }
.best { color:var(--ink); background:var(--hover); border:1px solid var(--line); }
.best:first-letter { color:var(--gold); }

.legend { color:var(--muted); font-size:.9rem; line-height:2; }
.legend .dot { display:inline-block; width:.5rem; height:.5rem; border-radius:50%; margin-right:.65rem; vertical-align:.08em; }
.legend .real { background:var(--ok); }
.legend .fake { background:var(--bad); }

[data-testid="stMetric"] { padding:.8rem 1rem; border:1px solid var(--line); border-radius:12px; background:var(--card); }
[data-testid="stMetricLabel"] p { color:var(--muted) !important; }
[data-testid="stMetricValue"] { color:var(--ink); font-weight:600; }

.stButton > button, [data-testid="stBaseButton-primary"], [data-testid="stBaseButton-secondary"] {
  border-radius:10px; min-height:46px; font-weight:600; }
.stButton > button[kind="primary"], [data-testid="stBaseButton-primary"] {
  background:var(--ink); color:#161616; border:1px solid var(--ink); }
.stButton > button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover {
  background:#fff; border-color:#fff; color:#161616; }
.stButton > button[kind="primary"]:disabled, [data-testid="stBaseButton-primary"]:disabled {
  background:var(--hover); color:var(--dim); border-color:var(--line); }

.stTextInput input, .stTextArea textarea { border-radius:10px !important; background:var(--card) !important;
  color:var(--ink) !important; border:1px solid var(--line) !important; }
.stTextInput input::placeholder, .stTextArea textarea::placeholder { color:var(--dim) !important; }
.stTextInput input:focus, .stTextArea textarea:focus { border-color:#4a4a4a !important; box-shadow:none !important; }
[data-testid="stTextInput"] [data-baseweb="input"], [data-testid="stTextArea"] [data-baseweb="textarea"] {
  background:var(--card) !important; border-radius:10px !important; border-color:var(--line) !important; }
[data-testid="stSelectbox"] [data-baseweb="select"] > div { background:var(--card); border:1px solid var(--line);
  border-radius:10px; color:var(--ink); }

[data-baseweb="tab-list"] { border-bottom:1px solid var(--line); gap:.4rem; }
[data-baseweb="tab"][aria-selected="true"], button[role="tab"][aria-selected="true"] { color:var(--ink) !important; }
[data-baseweb="tab-highlight"] { background:var(--ink) !important; }
[data-baseweb="tab-border"] { background:transparent !important; }

[data-testid="stAlert"] { background:var(--card); border:1px solid var(--line); border-radius:12px; color:#d4d4d4; }
[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:12px; overflow:hidden; }
.small-note { color:var(--dim); font-size:.8rem; text-align:center; margin-top:1rem; }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def get_predictor() -> Predictor:
    return Predictor()


@st.cache_data
def load_metrics() -> dict:
    if not METRICS_FILE.exists():
        return {}
    try:
        return json.loads(METRICS_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def test_f1(key: str, metrics: dict) -> float | None:
    value = metrics.get(key, {}).get("test", {}).get("f1")
    return float(value) if isinstance(value, (int, float)) else None


def best_available_model(available: list[str], metrics: dict) -> str | None:
    ranked = [(test_f1(key, metrics), key) for key in available]
    ranked = [(score, key) for score, key in ranked if score is not None]
    return max(ranked)[1] if ranked else (available[0] if available else None)


def ring(score: float, label: str) -> str:
    color = "#4cc38a" if label == "REAL" else "#f2727f"
    return f"""
    <div class="ring" style="--score:{score * 100:.1f};--ring:{color}">
      <div class="ring-inner"><div class="ring-score">{score:.0%}</div>
      <div class="ring-caption">Độ tin cậy</div></div>
    </div>"""


def metrics_table(metrics: dict, available: list[str]) -> pd.DataFrame:
    rows = []
    for key in available:
        res = metrics.get(key, {})
        test = res.get("test", {})
        rows.append({
            "Mô hình": MODEL_INFO.get(key, key),
            "Accuracy": test.get("accuracy"),
            "Precision": test.get("precision"),
            "Recall": test.get("recall"),
            "F1": test.get("f1"),
            "Train (giây)": res.get("train_seconds"),
        })
    return pd.DataFrame(rows)


predictor = get_predictor()
available = predictor.available()
metrics = load_metrics()
best_key = best_available_model(available, metrics)

st.markdown(
    """
<div class="hero">
  <h1>TruthLens <span>AI</span></h1>
  <p>Phân tích tín hiệu ngôn ngữ trong bài báo tiếng Anh và đối chiếu kết quả giữa các mô hình học máy.</p>
</div>
""",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### Trung tâm phân tích")
    if available:
        default_index = available.index(best_key) if best_key in available else 0
        chosen = st.selectbox(
            "Mô hình chính",
            available,
            index=default_index,
            format_func=lambda key: MODEL_INFO[key],
        )
        chosen_f1 = test_f1(chosen, metrics)
        if chosen == best_key and chosen_f1 is not None:
            st.markdown(
                f'<span class="pill best">★ F1 test cao nhất: {chosen_f1:.1%}</span>',
                unsafe_allow_html=True,
            )
        st.divider()
        st.caption(f"{len(available)} mô hình sẵn sàng")
        compare_all = st.toggle("So sánh tất cả mô hình", value=True)
    else:
        chosen = None
        compare_all = False
        st.error("Chưa tìm thấy model đã train.")
        st.code("python src/train_baseline.py", language="powershell")

    st.divider()
    st.markdown("**Quy ước**")
    st.markdown(
        '<div class="legend">'
        '<div><span class="dot real"></span>REAL  ·  có xu hướng là tin thật</div>'
        '<div><span class="dot fake"></span>FAKE  ·  có xu hướng là tin giả</div>'
        '</div>',
        unsafe_allow_html=True,
    )

predict_tab, benchmark_tab = st.tabs(["Phân tích", "Hiệu năng mô hình"])

with predict_tab:
    left, right = st.columns([1.08, .92], gap="large")
    with left:
        st.markdown("#### Nội dung cần kiểm tra")
        title = st.text_input("Tiêu đề", placeholder="Nhập tiêu đề bài báo tiếng Anh...")
        body = st.text_area("Nội dung", height=310, placeholder="Dán nội dung bài báo tại đây...")
        analyze = st.button("Phân tích ngay  →", type="primary", use_container_width=True, disabled=chosen is None)

    with right:
        st.markdown("#### Tổng quan")
        if not analyze:
            st.markdown(
                """
                <div class="glass" style="min-height:355px;display:grid;place-items:center;text-align:center">
                  <div><div style="font-size:3rem;color:#4a4a4a">◉</div>
                  <div style="color:#ededed;font-size:1.1rem;font-weight:600;margin-top:.5rem">Sẵn sàng phân tích</div>
                  <div style="color:#8b8b8b;margin-top:.35rem">Kết quả, độ tin cậy và so sánh model<br>sẽ xuất hiện tại đây.</div></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if analyze:
        if not title.strip() and not body.strip():
            st.warning("Bạn chưa nhập nội dung cần phân tích.")
        else:
            keys = available if compare_all else [chosen]
            results, errors = {}, {}
            with st.spinner("Đang phân tích tín hiệu ngôn ngữ..."):
                for key in keys:
                    try:
                        results[key] = predictor.predict(key, title, body)
                    except Exception as exc:
                        errors[key] = str(exc)
                if chosen not in results:
                    try:
                        results[chosen] = predictor.predict(chosen, title, body)
                    except Exception as exc:
                        errors[chosen] = str(exc)

            if chosen in results:
                result = results[chosen]
                with right:
                    verdict_class = "real" if result["label"] == "REAL" else "fake"
                    safe_name = html.escape(result["name"])
                    st.markdown(
                        f"""
                        <div class="verdict {verdict_class}">
                          <div class="label">Kết luận từ mô hình chính</div>
                          <div class="value">{result['label']}</div>
                          <div class="sub">{safe_name}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.markdown("<br>", unsafe_allow_html=True)
                    r1, r2 = st.columns([.9, 1.1])
                    with r1:
                        st.markdown(ring(result["confidence"], result["label"]), unsafe_allow_html=True)
                    with r2:
                        st.metric("Khả năng FAKE", f"{result['fake_prob']:.1%}")
                        st.metric("Khả năng REAL", f"{result['real_prob']:.1%}")
                    st.caption(f"Phản hồi trong {result['ms']:.1f} ms · {result['words']:,} từ sau làm sạch")
            elif errors:
                with right:
                    st.error("Không thể phân tích bằng mô hình đã chọn: " + errors.get(chosen, "Lỗi không xác định"))

            if len(results) > 1:
                st.divider()
                st.markdown("### So sánh mô hình")
                labels = [r["label"] for r in results.values()]
                agreement = max(labels.count("REAL"), labels.count("FAKE")) / len(labels)
                c1, c2, c3 = st.columns(3)
                c1.metric("Mức đồng thuận", f"{agreement:.0%}")
                c2.metric("Dự đoán REAL", labels.count("REAL"))
                c3.metric("Dự đoán FAKE", labels.count("FAKE"))

                items = list(results.items())
                for row_start in range(0, len(items), 4):
                    cols = st.columns(4)
                    for col, (key, item) in zip(cols, items[row_start:row_start + 4]):
                        score = test_f1(key, metrics)
                        badge = '<span class="pill best">★ Test tốt nhất</span>' if key == best_key and score is not None else ""
                        pill_class = "pill-real" if item["label"] == "REAL" else "pill-fake"
                        f1_text = f"F1 test {score:.1%}" if score is not None else "Chưa có metric test"
                        with col:
                            st.markdown(
                                f"""
                                <div class="model-card">
                                  <div class="model-name">{html.escape(item['name'])}</div>
                                  <div style="margin:.6rem 0"><span class="pill {pill_class}">{item['label']}</span> {badge}</div>
                                  <div style="color:#ededed;font-size:1.35rem;font-weight:600">{item['confidence']:.0%}</div>
                                  <div class="model-meta">Độ tin cậy dự đoán · {f1_text}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

                table_rows = []
                for key, item in results.items():
                    table_rows.append({
                        "Mô hình": item["name"],
                        "Kết luận": item["label"],
                        "P(FAKE)": item["fake_prob"],
                        "Độ tin cậy": item["confidence"],
                        "F1 test": test_f1(key, metrics),
                        "Thời gian (ms)": item["ms"],
                    })
                compare_df = pd.DataFrame(table_rows)
                st.dataframe(
                    compare_df,
                    hide_index=True,
                    use_container_width=True,
                    column_config={
                        "P(FAKE)": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
                        "Độ tin cậy": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
                        "F1 test": st.column_config.NumberColumn(format="%.3f"),
                        "Thời gian (ms)": st.column_config.NumberColumn(format="%.1f"),
                    },
                )
                if agreement < 1:
                    st.info("Các mô hình chưa đồng thuận. Ưu tiên mô hình có F1 test cao hơn và kiểm tra thêm nguồn tin.")

            for key, message in errors.items():
                st.caption(f"{MODEL_INFO.get(key, key)} không phản hồi: {message}")

with benchmark_tab:
    st.markdown("### Bảng xếp hạng trên tập test")
    table = metrics_table(metrics, available)
    if table.empty or table["F1"].isna().all():
        st.info("Số liệu sẽ xuất hiện sau khi các script train hoàn tất.")
    else:
        table = table.sort_values("F1", ascending=False, na_position="last").reset_index(drop=True)
        table.insert(0, "Hạng", range(1, len(table) + 1))
        top = table.iloc[0]
        a, b, c = st.columns(3)
        a.metric("Mô hình dẫn đầu", top["Mô hình"])
        b.metric("F1 test", f"{top['F1']:.1%}")
        c.metric("Accuracy", f"{top['Accuracy']:.1%}")
        st.dataframe(
            table,
            hide_index=True,
            use_container_width=True,
            column_config={
                "Accuracy": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
                "Precision": st.column_config.NumberColumn(format="%.3f"),
                "Recall": st.column_config.NumberColumn(format="%.3f"),
                "F1": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
                "Train (giây)": st.column_config.NumberColumn(format="%.1f"),
            },
        )
        st.markdown(
            '<div class="small-note">“Mô hình đáng tin nhất” được xếp theo F1 trên tập test, không chỉ theo confidence của một dự đoán.</div>',
            unsafe_allow_html=True,
        )