import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score

st.set_page_config(page_title="LinkedIn User Predictor", layout="wide")

INCOME_LABELS = {
    1: "1: Less than $10,000",
    2: "2: $10,000 to under $20,000",
    3: "3: $20,000 to under $30,000",
    4: "4: $30,000 to under $40,000",
    5: "5: $40,000 to under $50,000",
    6: "6: $50,000 to under $75,000",
    7: "7: $75,000 to under $100,000",
    8: "8: $100,000 to under $150,000",
    9: "9: $150,000 or more",
}


EDUCATION_LABELS = {
    1: "1: Less than high school",
    2: "2: High school incomplete",
    3: "3: High school graduate",
    4: "4: Some college, no degree",
    5: "5: Two-year associate degree",
    6: "6: Bachelor's degree",
    7: "7: Some postgraduate schooling",
    8: "8: Postgraduate degree",
}

#data cleaning
def clean_sm(x):
  x = np.where(x==1,1,0)
  return x

@st.cache_data
def load_and_clean_data():
    # Use relative path so it works both locally and on Streamlit Cloud
    s = pd.read_csv("social_media_usage.csv")
    
    ss = pd.DataFrame({
        "sm_li": clean_sm(s["web1h"]),
        "income": np.where(s["income"] > 9, np.nan, s["income"]),
        "education": np.where(s["educ2"] > 8, np.nan, s["educ2"]),
        "parent": np.where(s["par"] > 2, np.nan, clean_sm(s["par"])),
        "married": np.where(s["marital"] > 7, np.nan, clean_sm(s["marital"])),
        "female": np.where(s["gender"] == 2, 1, np.where(s["gender"] > 2, np.nan, 0)),
        "age": np.where(s["age"] > 98, np.nan, s["age"]),
    }).dropna()
    
    return ss

# Call the cached function to get your cleaned DataFrame
ss = load_and_clean_data()

FEATURES = ["income", "education", "parent", "married", "female", "age"]

@st.cache_resource
def load_model():
    ss = load_and_clean_data()
    X, y = ss[FEATURES], ss["sm_li"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=385, stratify=y
    )
    model = LogisticRegression(class_weight="balanced").fit(X_train, y_train)
    return model, X_test, y_test


def predict_one(model, income, education, parent, married, female, age, threshold=0.5):
    row = pd.DataFrame([[income, education, parent, married, female, age]],
                       columns=FEATURES)
    prob = model.predict_proba(row)[0, 1]
    return prob, int(prob >= threshold)

def build_message(p, prob):
    if prob >= 0.65:
        tier, channel = "High-priority", "LinkedIn InMail or sponsored content"
    elif prob >= 0.45:
        tier, channel = "Mid-priority", "LinkedIn retargeting alongside email"
    else:
        tier, channel = "Low-priority", "email or broader display advertising"
    return (f"{tier}: {p['age']}-year-old {EDUCATION_LABELS[p['education']].lower()}, "
            f"household income {INCOME_LABELS[p['income']].lower()}. "
            f"Predicted LinkedIn probability {prob:.0%}. Recommended channel: {channel}.")

#### title of app
st.title('LinkedIn User Predictor')
st.caption("Marketing Tool: Using just six pieces of information, estimate who is a LinkedIn User")
st.divider()

model, X_test, y_test = load_model()
test_probs = model.predict_proba(X_test)[:, 1]

##two tabs (one for prediction and one for data analytics)
tab_predict, tab_insights = st.tabs(["Predict a LinkedIn User", "Data & Insights"])
with tab_predict:
    left, right = st.columns([1, 1], gap="large")

    with left: # prediction tab, all inputs in model go here.
        with st.form("profile"):
            st.subheader("Prospect Demographics")
            income = st.selectbox("1. Household income", options=list(INCOME_LABELS),
                              format_func=INCOME_LABELS.get, index=5)
            education = st.selectbox("2. Highest education", options=list(EDUCATION_LABELS),
                                 format_func=EDUCATION_LABELS.get, index=5)
            age = st.slider("3. Age", min_value=18, max_value=97, value=42)
            parent_sel = st.radio("4. Parent of a child under 18?", ["No", "Yes"],
                                  index=0, horizontal=False)
            married_sel = st.radio("5. Currently married?", ["No", "Yes"], index = 0, horizontal = False)
            female_sel = st.radio("6. Male or Female?", ["Female", "Male"], index = 0, horizontal = False)
            go = st.form_submit_button("Predict LinkedIn Use")

        if go:
            st.session_state.pop("msg", None)
            st.session_state.p = {
                "income": income,
                "education": education,
                "parent": int(parent_sel == "Yes"),
                "married": int(married_sel == "Yes"),
                "female": int(female_sel == "Female"),
                "age": age,
            }

     

    ##Right tab
    with right:
        p = st.session_state.get("p")

        if p is None:
            st.info("Set a profile on the left, then press **Predict LinkedIn use**.")
        else:
            threshold = st.slider("Decision threshold",
                                  min_value=0.30, max_value=0.80, value=0.50, step=0.01)
            prob, _ = predict_one(model, **p)
            pred = int(prob >= threshold)
            pct = (test_probs < prob).mean() * 100

            a, b = st.columns(2)
            a.metric("Probability of using LinkedIn", f"{prob:.1%}")
            b.metric("Scores higher than", f"{pct:.0f}%")

            st.progress(float(prob))

            if pred == 1:
                st.success("Predicted: LinkedIn user")
            else:
                st.warning("Predicted: not a LinkedIn user")

            preds = (test_probs >= threshold).astype(int)
            st.caption(f"At this threshold the model's test-set precision is "
                       f"{precision_score(y_test, preds, zero_division=0):.2f} and recall "
                       f"is {recall_score(y_test, preds):.2f}.")
            st.divider()
            st.caption(f"Scored: {INCOME_LABELS[p['income']]} | "
                       f"{EDUCATION_LABELS[p['education']]} | age {p['age']} | "
                       f"parent {'Yes' if p['parent'] else 'No'} | "
                       f"married {'Yes' if p['married'] else 'No'} | "
                       f"female {'Yes' if p['female'] else 'No'}")
    

with tab_insights:
    st.subheader("Data & Insights")
    m1, m2, = st.columns(2)
    m1.metric("LinkedIn users in sample", f"{ss['sm_li'].mean():.1%}")
    m2.metric("Respondents", f"{len(ss):,}")
   

    p = st.session_state.get("p")

    # income
    inc = ss.groupby("income")["sm_li"].mean()
    st.subheader("LinkedIn use by income level")
    st.bar_chart(pd.DataFrame({
        "Income level": [INCOME_LABELS[int(i)] for i in inc.index],
        "Share using LinkedIn": inc.values,
        "Who": ["This prospect" if p and int(i) == p["income"] else "All respondents"
                for i in inc.index],
    }), x="Income level", y="Share using LinkedIn", color="Who",
        horizontal=True, sort=False)

    # education
    edu = ss.groupby("education")["sm_li"].mean()
    st.subheader("LinkedIn use by education level")
    st.bar_chart(pd.DataFrame({
        "Education level": [EDUCATION_LABELS[int(i)] for i in edu.index],
        "Share using LinkedIn": edu.values,
        "Who": ["This prospect" if p and int(i) == p["education"] else "All respondents"
                for i in edu.index],
    }), x="Education level", y="Share using LinkedIn", color="Who",
        horizontal=True, sort=False)

    # age
    bands = pd.cut(ss["age"], bins=[17, 29, 39, 49, 59, 69, 79, 97],
                   labels=["18-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80+"])
    age_rates = ss.groupby(bands, observed=True)["sm_li"].mean()
    p_band = str(pd.cut([p["age"]], bins=[17, 29, 39, 49, 59, 69, 79, 97],
                        labels=["18-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80+"])[0]) if p else ""

    st.subheader("LinkedIn use by age group")
    st.bar_chart(pd.DataFrame({
        "Age group": age_rates.index.astype(str),
        "Share using LinkedIn": age_rates.values,
        "Who": ["This prospect" if str(i) == p_band else "All respondents"
                for i in age_rates.index],
    }), x="Age group", y="Share using LinkedIn", color="Who",
        horizontal=True, sort=False)

    if p is not None:
        st.caption(f"This prospect: income {INCOME_LABELS[p['income']]}, "
                   f"{EDUCATION_LABELS[p['education']]}, age {p['age']} ({p_band}).")
    st.subheader("CONCLUSION")
    st.caption("Average percentage point change in predicted probability for a one unit increase (holding all other factors fixed)")

    #avg proportion change
    prob_ame = model.predict_proba(X_test)[:,1]
    ame = np.mean(prob_ame * (1 - prob_ame)) * model.coef_[0]
    ame_df = pd.DataFrame({
        "Feature": X_test.columns,
        "Average_Marginal_Effect": ame,
        "Percent change": (ame*100).round(2)
    })
    st.dataframe(ame_df, hide_index=True)
    
##SIDEBAR:
    with st.sidebar:
        if p is not None:
            prob_sb = predict_one(model, **p)[0]

            c1, c2 = st.columns(2)
            if c1.button("Marketing Message", use_container_width=True):
                st.session_state.msg = build_message(p, prob_sb)
            if c2.button("Clear", use_container_width=True):
                st.session_state.pop("msg", None)

            if "msg" in st.session_state:
                st.success(st.session_state.msg)

            st.download_button(
                "Download this profile (CSV)",
                pd.DataFrame([p]).to_csv(index=False),
                "prospect.csv",
                "text/csv"
            )
        else:
            st.info("Enter prospect demographics to generate a marketing message.")
        


    st.divider()
    st.caption(f"Logistic regression trained on 80% of {len(ss):,} respondents.")  
