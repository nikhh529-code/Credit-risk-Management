
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

from pathlib import Path

# -------------------- Page setup --------------------
st.set_page_config(
    page_title="Credit Risk Predictor",
    page_icon="💳",
    layout="wide",
)

MODEL_PATH = Path(__file__).parent / "credit_risk_model.pkl"

st.title("💳 Credit Risk Prediction")

st.write(
    "Enter an applicant's details to estimate the probability "
    "of loan default and understand the factors influencing the prediction."
)

# -------------------- Load model --------------------
@st.cache_resource
def load_model(path):
    return joblib.load(path)


if not MODEL_PATH.exists():
    st.error("Model file not found. Keep the model in the same folder as app.py.")
    st.stop()

try:
    model = load_model(str(MODEL_PATH))
except Exception as exc:
    st.error(f"Could not load model: {exc}")
    st.stop()


# -------------------- SHAP setup --------------------
# Your saved model is an sklearn Pipeline containing:
# preprocessor and classifier.

try:
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

except (AttributeError, KeyError):
    st.error(
        "The saved model must contain pipeline steps named "
        "'preprocessor' and 'classifier'."
    )
    st.stop()


@st.cache_resource
def load_explainer(_classifier):
    return shap.TreeExplainer(_classifier)


# -------------------- SHAP explanation function --------------------
def explain_prediction(applicant):

    # Transform applicant using the SAME preprocessing
    # pipeline used during model training.

    transformed = preprocessor.transform(applicant)

    # Convert sparse matrix to dense array if required.
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    transformed = np.asarray(transformed)

    # Get transformed feature names
    try:
        feature_names = preprocessor.get_feature_names_out()

        if len(feature_names) != transformed.shape[1]:
            raise ValueError("Feature-name count mismatch")

    except Exception:
        feature_names = [
            f"Feature_{i}"
            for i in range(transformed.shape[1])
        ]

    # Calculate SHAP values for XGBoost classifier
    explainer = load_explainer(classifier)

    shap_output = explainer(transformed)

    shap_values = shap_output.values
    base_values = shap_output.base_values

    # We explain class 1 = loan default.
    classes = list(classifier.classes_)
    default_index = classes.index(1) if 1 in classes else 1

    # Handle different SHAP output formats.
    if isinstance(shap_values, list):
        shap_values = shap_values[default_index]

    shap_values = np.asarray(shap_values)

    if shap_values.ndim == 3:
        shap_values = shap_values[0, :, default_index]

    elif shap_values.ndim == 2:
        shap_values = shap_values[0]

    elif shap_values.ndim == 1:
        pass

    else:
        raise ValueError("Unexpected SHAP output dimensions.")

    base_values = np.asarray(base_values)

    if base_values.ndim == 2:
        base_value = base_values[0, default_index]

    elif base_values.ndim == 1:
        base_value = (
            base_values[default_index]
            if len(base_values) > 1
            else base_values[0]
        )

    else:
        base_value = float(base_values)

    # Construct an explanation for the waterfall plot.
    explanation = shap.Explanation(
        values=shap_values,
        base_values=float(base_value),
        data=transformed[0],
        feature_names=list(feature_names),
    )

    return explanation


# -------------------- Applicant information --------------------
st.subheader("Applicant Information")

with st.form("credit_risk_form"):

    left, middle, right = st.columns(3)

    with left:

        person_age = st.number_input(
            "Age (years)",
            min_value=18,
            max_value=100,
            value=30,
            step=1
        )

        person_income = st.number_input(
            "Annual income",
            min_value=1,
            value=50000,
            step=1000,
            help="Use the same currency and scale as your training dataset."
        )

        person_emp_length = st.number_input(
            "Employment length (years)",
            min_value=0.0,
            max_value=100.0,
            value=5.0,
            step=0.5
        )

        person_home_ownership = st.selectbox(
            "Home ownership",
            ["RENT", "MORTGAGE", "OWN", "OTHER"]
        )

    with middle:

        loan_intent = st.selectbox(
            "Loan purpose",
            [
                "PERSONAL",
                "EDUCATION",
                "MEDICAL",
                "VENTURE",
                "HOMEIMPROVEMENT",
                "DEBTCONSOLIDATION",
            ]
        )

        loan_grade = st.selectbox(
            "Loan grade",
            ["A", "B", "C", "D", "E", "F", "G"]
        )

        loan_amnt = st.number_input(
            "Loan amount",
            min_value=1,
            value=10000,
            step=500
        )

        loan_int_rate = st.number_input(
            "Loan interest rate (%)",
            min_value=0.0,
            max_value=100.0,
            value=10.0,
            step=0.25
        )

    with right:

        loan_percent_income = st.number_input(
            "Loan amount / annual income",
            min_value=0.0,
            max_value=10.0,
            value=min(10000 / 50000, 10.0),
            step=0.01,
            help="Enter ratio, not percentage. 0.20 means 20%."
        )

        cb_person_default_on_file = st.selectbox(
            "Historical default on file",
            ["N", "Y"]
        )

        cb_person_cred_hist_length = st.number_input(
            "Credit history length (years)",
            min_value=0.0,
            max_value=100.0,
            value=5.0,
            step=0.5
        )

    submitted = st.form_submit_button(
        "Predict Credit Risk",
        type="primary",
        use_container_width=True
    )


# -------------------- Prediction --------------------
if submitted:

    applicant = pd.DataFrame([{
        "person_age": person_age,
        "person_income": person_income,
        "person_emp_length": person_emp_length,
        "loan_amnt": loan_amnt,
        "loan_int_rate": loan_int_rate,
        "loan_percent_income": loan_percent_income,
        "cb_person_cred_hist_length": cb_person_cred_hist_length,
        "person_home_ownership": person_home_ownership,
        "loan_intent": loan_intent,
        "loan_grade": loan_grade,
        "cb_person_default_on_file": cb_person_default_on_file,
    }])

    if person_emp_length > person_age:

        st.warning(
            "Employment length is greater than applicant age. "
            "Please review the inputs."
        )

    elif loan_amnt > person_income:

        st.warning(
            "Loan amount exceeds annual income. "
            "Please review the inputs."
        )

    else:

        try:

            prediction = int(model.predict(applicant)[0])

            probability = None

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(applicant)[0]

                classes = list(model.classes_)

                if 1 in classes:
                    probability = float(
                        probabilities[classes.index(1)]
                    )

            # -------------------- Prediction result --------------------

            st.divider()

            st.header("Prediction Result")

            result_col, prob_col = st.columns(2)

            with result_col:

                if prediction == 1:

                    st.error(
                        "⚠️ Higher Risk: Model predicts potential loan default."
                    )

                else:

                    st.success(
                        "✅ Lower Risk: Model predicts no loan default."
                    )

            with prob_col:

                if probability is not None:

                    st.metric(
                        "Estimated Default Probability",
                        f"{probability:.2%}"
                    )

                    st.progress(
                        min(max(probability, 0.0), 1.0)
                    )

            # -------------------- SHAP explanation --------------------

            st.divider()

            st.header("🔍 Why did the model make this prediction?")

            st.write(
                "SHAP (SHapley Additive exPlanations) identifies "
                "how each input feature contributes to the model's "
                "default prediction."
            )

            try:

                explanation = explain_prediction(applicant)

                if prediction == 1:

                    st.markdown(
                        "**Factors influencing the higher-risk prediction:**"
                    )

                else:

                    st.markdown(
                        "**Factors influencing the lower-risk prediction:**"
                    )

                st.info(
                    "Red features push the model's default score higher. "
                    "Blue features push it lower. These contributions "
                    "are relative to the model's baseline."
                )

                # -------------------- Waterfall plot --------------------

                st.subheader("Feature Contribution Analysis")

                fig = plt.figure(figsize=(11, 7))

                shap.plots.waterfall(
                    explanation,
                    max_display=12,
                    show=False
                )

                fig = plt.gcf()

                st.pyplot(fig, clear_figure=True)

                plt.close(fig)

                # -------------------- Top contributing features --------------------

                st.subheader("Most Influential Factors")

                shap_df = pd.DataFrame({
                    "Feature": explanation.feature_names,
                    "Applicant Value": explanation.data,
                    "SHAP Contribution": explanation.values
                })

                shap_df["Absolute Impact"] = (
                    shap_df["SHAP Contribution"].abs()
                )

                shap_df = shap_df.sort_values(
                    "Absolute Impact",
                    ascending=False
                )

                top_features = shap_df.head(10).copy()

                top_features["Effect on Default Score"] = (
                    top_features["SHAP Contribution"].apply(
                        lambda x: (
                            "Increases default score"
                            if x > 0
                            else "Decreases default score"
                            if x < 0
                            else "No contribution"
                        )
                    )
                )

                st.dataframe(
                    top_features[
                        [
                            "Feature",
                            "Applicant Value",
                            "SHAP Contribution",
                            "Effect on Default Score"
                        ]
                    ].round(4),
                    use_container_width=True,
                    hide_index=True
                )

                st.caption(
                    "SHAP contributions are measured on the model's "
                    "output scale (typically raw XGBoost margin/log-odds), "
                    "not directly in percentage points of default probability."
                )

            except Exception as shap_error:

                st.warning(
                    f"Prediction succeeded, but SHAP explanation "
                    f"could not be generated: {shap_error}"
                )

            # -------------------- Applicant data --------------------

            with st.expander("View Submitted Applicant Information"):

                st.dataframe(
                    applicant,
                    use_container_width=True
                )

            st.caption(
                "This application provides a machine-learning estimate, "
                "not a guarantee or an actual lending decision. "
                "SHAP explains model behaviour, not causation. "
                "Validate model performance and fairness before "
                "using predictions in real lending decisions."
            )

        except Exception as exc:

            st.error(f"Prediction failed: {exc}")

            st.info(
                "Check that the saved pickle contains the complete "
                "fitted preprocessing and classification pipeline."
            )
