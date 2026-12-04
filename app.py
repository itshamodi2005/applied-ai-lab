"""Run with: streamlit run app.py"""
import pandas as pd
import streamlit as st
from portfolio.tickets import LABELS, train_model, route_ticket, evaluate
from portfolio.forecast import demo_data, backtest, forecast, mae

st.set_page_config(page_title="Applied AI Lab", page_icon="📊", layout="wide")
st.title("Applied AI Lab")
st.caption("Two educational business AI prototypes | Fictional / synthetic data only")

@st.cache_resource
def ticket_model():
    return train_model()

tickets, retail = st.tabs(["Support ticket routing", "Retail demand forecasting"])

with tickets:
    st.header("Support ticket routing")
    st.write("Explore NLP-based routing of fictional English customer support messages.")
    message = st.text_area("Ticket", "I was charged twice for my subscription.")
    threshold = st.slider("Human review threshold", 0.25, 0.95, 0.45, 0.05)
    if message.strip():
        result = route_ticket(ticket_model(), message, threshold)
        st.metric("Suggested queue", result["suggested_queue"])
        if result["needs_review"]:
            st.warning("Low model score: send to a human reviewer.")
        st.bar_chart(pd.Series(result["scores"], name="Model score"))
    else:
        st.info("Enter a ticket to get a suggested queue.")
    st.caption("Model scores are not calibrated confidence estimates. Do not enter real customer data.")
    evaluation = evaluate(ticket_model())
    st.subheader("Held-out evaluation")
    st.metric("Macro F1 (toy data)", f'{evaluation["report"]["macro avg"]["f1-score"]:.2f}')
    st.dataframe(pd.DataFrame(evaluation["matrix"], index=LABELS, columns=LABELS))
    st.caption("Rows: actual queues; columns: predicted queues. Twelve fictional held-out examples are not representative of production performance.")

with retail:
    st.header("Retail demand forecasting")
    st.write("Compare a Ridge regression forecast to a seasonal-naive baseline on a synthetic daily demand series.")
    seed = st.number_input("Synthetic data seed", min_value=0, max_value=9999, value=42)
    series = demo_data(seed=int(seed))
    results = backtest(series)
    errors = mae(results)
    a, b = st.columns(2)
    a.metric("Ridge MAE", f'{errors["ridge"]:.2f} units')
    b.metric("Seasonal-naive MAE", f'{errors["seasonal_naive"]:.2f} units')
    st.line_chart(results)
    st.caption("28-day rolling-origin backtest, four 7-day forecasts. Lower MAE is better.")
    horizon = st.slider("Future forecast days", 1, 14, 7)
    dates = pd.date_range(series.index[-1] + pd.Timedelta(days=1), periods=horizon)
    upcoming = pd.Series(forecast(series, horizon), index=dates, name="forecast")
    st.line_chart(pd.concat([series.tail(28), upcoming], axis=1))
    st.dataframe(upcoming.round(1).to_frame())
    st.caption("Synthetic demand has an assumed trend and weekly seasonality. Not suitable for actual inventory decisions without validation.")
