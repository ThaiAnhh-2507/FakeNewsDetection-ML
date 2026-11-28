"""Giao diện Streamlit. Chạy: python -m streamlit run app.py"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from predictor import MODEL_INFO, Predictor  # noqa: E402

METRICS_FILE = ROOT / "models" / "metrics.json"

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="wide")

st.markdown("""
<style>
:root{--blue:#2563eb;--text:#172033;--muted:#667085;--line:#e3e8f0;--real:#059669;--fake:#dc2626}
.stApp{background:#f5f7fb;color:var(--text)}
[data-testid="stHeader"]{background:rgba(245,247,251,.88)}
[data-testid="stSidebar"]{background:#fff;border-right:1px solid var(--line)}
.block-container{max-width:1160px;padding-top:1.5rem;padding-bottom:3rem}
.hero{background:#fff;border:1px solid var(--line);border-radius:18px;padding:1.5rem 1.7rem;margin-bottom:1rem;box-shadow:0 8px 28px rgba(15,23,42,.06)}
.hero h1{font-size:2rem;color:var(--text);margin:0 0 .3rem;letter-spacing:-.03em}
.hero p{color:var(--muted);margin:0}
.card{background:#fff;border:1px solid var(--line);border-radius:16px;padding:1.1rem;box-shadow:0 6px 20px rgba(15,23,42,.045)}
.empty{min-height:358px;display:grid;place-items:center;text-align:center}
.empty-icon{font-size:2.7rem;color:var(--blue)}
.empty-title{font-size:1.1rem;font-weight:750;margin-top:.45rem;color:var(--text)}
.empty-sub{font-size:.9rem;color:var(--muted);margin-top:.3rem}
.verdict{border-radius:16px;padding:1.15rem;border:1px solid;min-height:125px}
.verdict.real{background:#ecfdf5;border-color:#a7f3d0}.verdict.fake{background:#fef2f2;border-color:#fecaca}
.verdict .small{font-size:.72rem;font-weight:800;letter-spacing:.09em;color:var(--muted)}
.verdict .big{font-size:2rem;font-weight:850;margin:.1rem 0}.verdict.real .big{color:var(--real)}.verdict.fake .big{color:var(--fake)}
.verdict .model{color:var(--muted);font-size:.88rem}
.ring{width:136px;height:136px;border-radius:50%;display:grid;place-items:center;margin:auto;position:relative;background:conic-gradient(var(--color) calc(var(--score)*1%),#e7ecf3 0)}
.ring:before{content:"";position:absolute;inset:12px;border-radius:50%;background:#fff}
.ring-content{position:relative;text-align:center}.ring-value{font-size:1.55rem;font-weight:850;color:var(--text)}.ring-label{font-size:.68rem;color:var(--muted);margin-top:.3rem}
.model-card{background:#fff;border:1px solid var(--line);border-radius:14px;padding:.95rem;min-height:142px}
.model-title{font-weight:750;color:var(--text);min-height:42px}.model-score{font-size:1.35rem;font-weight:850;color:var(--text);margin-top:.55rem}.model-meta{font-size:.78rem;color:var(--muted)}
.pill{display:inline-block;border-radius:999px;padding:.2rem .55rem;font-size:.7rem;font-weight:800}.pill-real{background:#d1fae5;color:#047857}.pill-fake{background:#fee2e2;color:#b91c1c}.pill-best{background:#fef3c7;color:#92400e;margin-left:.2rem}
[data-testid="stMetric"]{background:#fff;border:1px solid var(--line);border-radius:13px;padding:.75rem .9rem}
.stButton>button{min-height:44px;border-radius:10px;font-weight:750}.stButton>button[kind="primary"]{background:var(--blue);border:0}
.stTextInput input,.stTextArea textarea{background:#fff!important;color:var(--text)!important;border-radius:11px!important;border-color:#d7deea!important}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:13px;overflow:hidden}
h1,h2,h3,h4,p,label{color:var(--text)}
.note{font-size:.78rem;color:var(--muted);text-align:center;margin-top:.75rem}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_predictor():
    return Predictor()


@st.cache_data
def load_metrics():
    if not METRICS_FILE.exists():
        return {}
    try:
        return json.loads(METRICS_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def model_f1(key, metrics):
    value = metrics.get(key, {}).get("test", {}).get("f1")
    return float(value) if isinstance(value, (int, float)) else None


def best_model(available, metrics):
    ranked = [(model_f1(key, metrics), key) for key in available]
    ranked = [(score, key) for score, key in ranked if score is not None]
    return max(ranked)[1] if ranked else (available[0] if available else None)


def confidence_ring(result):
    color = "#059669" if result["label"] == "REAL" else "#dc2626"
    return f'''<div class="ring" style="--score:{result['confidence']*100:.1f};--color:{color}">
    <div class="ring-content"><div class="ring-value">{result['confidence']:.0%}</div><div class="ring-label">ĐỘ TIN CẬY</div></div></div>'''


predictor = get_predictor()
available = predictor.available()
metrics = load_metrics()
best_key = best_model(available, metrics)

st.markdown("""<div class="hero"><h1>📰 Fake News Detector</h1>
<p>Phân tích bài báo tiếng Anh và so sánh kết quả giữa các mô hình học máy.</p></div>""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### Thiết lập")
    if available:
        default = available.index(best_key) if best_key in available else 0
        chosen = st.selectbox("Mô hình chính", available, index=default, format_func=lambda k: MODEL_INFO[k])
        chosen_f1 = model_f1(chosen, metrics)
        if chosen == best_key and chosen_f1 is not None:
            st.success(f"Mô hình có F1 test cao nhất: {chosen_f1:.1%}")
        compare_all = st.toggle("So sánh tất cả mô hình", value=True)
        st.caption(f"Đang có {len(available)} mô hình sẵn sàng")
    else:
        chosen, compare_all = None, False
        st.error("Chưa có model đã train.")
        st.code("python src/train_baseline.py", language="powershell")
    st.divider()
    st.markdown("🟢 **REAL**: có xu hướng là tin thật")
    st.markdown("🔴 **FAKE**: có xu hướng là tin giả")

predict_tab, metrics_tab = st.tabs(["Phân tích", "Hiệu năng mô hình"])

with predict_tab:
    left, right = st.columns([1.08, .92], gap="large")
    with left:
        st.subheader("Nội dung bài báo")
        title = st.text_input("Tiêu đề", placeholder="Nhập tiêu đề tiếng Anh...")
        body = st.text_area("Nội dung", height=300, placeholder="Dán nội dung bài báo tại đây...")
        analyze = st.button("Phân tích", type="primary", use_container_width=True, disabled=chosen is None)

    with right:
        st.subheader("Kết quả")
        result_box = st.container()
        if not analyze:
            result_box.markdown('''<div class="card empty"><div><div class="empty-icon">◉</div>
            <div class="empty-title">Sẵn sàng phân tích</div><div class="empty-sub">Kết quả và độ tin cậy sẽ xuất hiện tại đây.</div></div></div>''', unsafe_allow_html=True)

    if analyze:
        if not title.strip() and not body.strip():
            with right:
                st.warning("Hãy nhập tiêu đề hoặc nội dung.")
        else:
            keys = available if compare_all else [chosen]
            results, errors = {}, {}
            with st.spinner("Đang phân tích..."):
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

            with right:
                if chosen in results:
                    result = results[chosen]
                    css = "real" if result["label"] == "REAL" else "fake"
                    st.markdown(f'''<div class="verdict {css}"><div class="small">KẾT LUẬN</div>
                    <div class="big">{result['label']}</div><div class="model">{result['name']}</div></div>''', unsafe_allow_html=True)
                    st.markdown("<br>", unsafe_allow_html=True)
                    a, b = st.columns([.9, 1.1])
                    with a:
                        st.markdown(confidence_ring(result), unsafe_allow_html=True)
                    with b:
                        st.metric("Khả năng FAKE", f"{result['fake_prob']:.1%}")
                        st.metric("Khả năng REAL", f"{result['real_prob']:.1%}")
                    st.caption(f"{result['ms']:.1f} ms · {result['words']:,} từ sau làm sạch")
                else:
                    st.error(errors.get(chosen, "Không thể dự đoán."))

            if len(results) > 1:
                st.divider()
                st.subheader("So sánh các mô hình")
                labels = [r["label"] for r in results.values()]
                agreement = max(labels.count("REAL"), labels.count("FAKE")) / len(labels)
                x, y, z = st.columns(3)
                x.metric("Mức đồng thuận", f"{agreement:.0%}")
                y.metric("Dự đoán REAL", labels.count("REAL"))
                z.metric("Dự đoán FAKE", labels.count("FAKE"))

                cols = st.columns(min(4, len(results)))
                for col, (key, item) in zip(cols, results.items()):
                    pill = "pill-real" if item["label"] == "REAL" else "pill-fake"
                    f1 = model_f1(key, metrics)
                    best_badge = '<span class="pill pill-best">Tốt nhất</span>' if key == best_key and f1 is not None else ""
                    f1_text = f"F1 test {f1:.1%}" if f1 is not None else "Chưa có F1 test"
                    with col:
                        st.markdown(f'''<div class="model-card"><div class="model-title">{item['name']}</div>
                        <span class="pill {pill}">{item['label']}</span>{best_badge}
                        <div class="model-score">{item['confidence']:.0%}</div><div class="model-meta">Độ tin cậy · {f1_text}</div></div>''', unsafe_allow_html=True)

                rows = [{"Mô hình": r["name"], "Kết luận": r["label"], "P(FAKE)": r["fake_prob"],
                         "Độ tin cậy": r["confidence"], "F1 test": model_f1(k, metrics), "Thời gian (ms)": r["ms"]}
                        for k, r in results.items()]
                st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True,
                    column_config={
                        "P(FAKE)": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=1),
                        "Độ tin cậy": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=1),
                        "F1 test": st.column_config.NumberColumn(format="%.3f"),
                        "Thời gian (ms)": st.column_config.NumberColumn(format="%.1f")})
                if agreement < 1:
                    st.info("Các mô hình chưa đồng thuận. Nên ưu tiên model có F1 test cao hơn và kiểm tra thêm nguồn tin.")

            for key, message in errors.items():
                st.caption(f"{MODEL_INFO.get(key, key)}: {message}")

with metrics_tab:
    st.subheader("Xếp hạng trên tập test")
    rows = []
    for key in available:
        test = metrics.get(key, {}).get("test", {})
        rows.append({"Mô hình": MODEL_INFO.get(key, key), "Accuracy": test.get("accuracy"),
                     "Precision": test.get("precision"), "Recall": test.get("recall"),
                     "F1": test.get("f1"), "Train (giây)": metrics.get(key, {}).get("train_seconds")})
    table = pd.DataFrame(rows)
    if table.empty or table["F1"].isna().all():
        st.info("Số liệu sẽ xuất hiện sau khi các model được train.")
    else:
        table = table.sort_values("F1", ascending=False, na_position="last").reset_index(drop=True)
        table.insert(0, "Hạng", range(1, len(table) + 1))
        top = table.iloc[0]
        a, b, c = st.columns(3)
        a.metric("Mô hình dẫn đầu", top["Mô hình"])
        b.metric("F1 test", f"{top['F1']:.1%}")
        c.metric("Accuracy", f"{top['Accuracy']:.1%}")
        st.dataframe(table, hide_index=True, use_container_width=True,
            column_config={"Accuracy": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=1),
                           "F1": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=1),
                           "Precision": st.column_config.NumberColumn(format="%.3f"),
                           "Recall": st.column_config.NumberColumn(format="%.3f"),
                           "Train (giây)": st.column_config.NumberColumn(format="%.1f")})
        st.markdown('<div class="note">Mô hình tốt nhất được xếp theo F1 trên tập test, không chỉ theo confidence của một dự đoán.</div>', unsafe_allow_html=True)
