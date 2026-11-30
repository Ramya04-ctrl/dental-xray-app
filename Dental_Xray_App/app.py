import os
import pandas as pd
import streamlit as st
import core

st.set_page_config(page_title="Dental X-ray Screening", page_icon="🦷", layout="wide")


@st.cache_resource(show_spinner="Loading the AI model...")
def get_model():
    return core.load_model()


st.title("🦷 Dental X-ray Disease Screening")
st.caption("AI screening aid using Deep Learning + Computer Vision. Not a medical diagnosis.")

if not os.path.exists(core.MODEL_PATH):
    st.error("Model file not found. Put best_model.keras and model_info.json inside the 'models' folder.")
    st.stop()

info = core.load_info()
classes = info["classes"]
model = get_model()

tab1, tab2, tab3 = st.tabs(["Screen an X-ray", "Model results", "About"])

with tab1:
    with st.sidebar:
        st.header("Optional details")
        age_group = st.selectbox("Age group", ["Not given", "Under 18", "18-40", "41-60", "Over 60"])
        symptoms = st.multiselect("Any of these symptoms?", core.RED_FLAGS)
    up = st.file_uploader("Upload a dental X-ray (PNG or JPG)", type=["png", "jpg", "jpeg"])
    if up is not None:
        data = up.getvalue()
        res = core.predict(model, classes, data, up.name, symptoms)
        if not res["ok"]:
            st.error("This image cannot be used:")
            for r in res["reasons"]:
                st.write("- " + r)
        else:
            c1, c2 = st.columns(2)
            c1.image(res["gray"], caption="Processed X-ray", width="stretch")
            c2.image(res["heatmap"], caption="Grad-CAM: where the AI looked", width="stretch")
            st.subheader(f"Predicted: {res['condition']}  ({res['confidence'] * 100:.1f}%)")
            if res["uncertain"]:
                st.warning("The model is not very sure about this image. Please see a dentist.")
            if res["flags"]:
                st.error("Reported symptoms: " + ", ".join(res["flags"]))
            st.write(res["meaning"])
            st.info("Urgency: " + res["urgency"])
            st.bar_chart(pd.Series(res["probs"], name="Probability"))
            st.markdown("**Suggested next steps (draft):**")
            for a in res["advice"]:
                st.write("- " + a)
            pdf, ref = core.build_pdf_bytes(res, age_group)
            st.download_button("⬇️ Download PDF report", pdf, file_name=f"{ref}.pdf", mime="application/pdf")
            st.caption(core.DISCLAIMER)

with tab2:
    st.subheader("Model comparison (test set)")
    p = os.path.join(core.HERE, "models", "model_comparison.csv")
    if os.path.exists(p):
        st.dataframe(pd.read_csv(p), hide_index=True)
    cmp_img = os.path.join(core.HERE, "models", "confusion_matrix.png")
    if os.path.exists(cmp_img):
        st.image(cmp_img, caption="Confusion matrix", width=450)

with tab3:
    st.markdown("""
**How it works**
1. The image is checked (real X-ray-like image, size, contrast).
2. OpenCV cleans it (denoise, CLAHE, resize).
3. A MobileNetV2 deep-learning model predicts one of 3 classes: Dental Caries, Gum Disease, Extra Teeth.
4. Grad-CAM shows where the model looked.
5. Rules turn the result into advice and a PDF report.

**Limits:** small training set, no patient IDs, screening aid only. A dentist must confirm everything.
Uploaded images are not stored.
""")
