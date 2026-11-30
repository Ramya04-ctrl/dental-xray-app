"""All the AI logic: image check, preprocessing, prediction, Grad-CAM, advice and PDF."""
import os, io, json, datetime
import numpy as np
import cv2
import tensorflow as tf
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "models", "best_model.keras")
INFO_PATH = os.path.join(HERE, "models", "model_info.json")

KNOWLEDGE = {
    "Dental Caries": {
        "meaning": "The X-ray pattern is similar to tooth decay (cavity).",
        "advice": ["Book a dental check-up to confirm the finding.",
                   "Reduce sugary snacks and drinks.",
                   "Brush twice a day with fluoride toothpaste and clean between teeth."],
        "urgency": "Routine - see a dentist soon"},
    "Gum Disease": {
        "meaning": "The X-ray pattern is similar to gum (periodontal) disease or bone loss around teeth.",
        "advice": ["See a dentist or periodontist for a gum examination.",
                   "Brush gently twice a day and floss daily.",
                   "Do not smoke or chew tobacco; they make gum disease worse."],
        "urgency": "Routine - see a dentist soon"},
    "Extra Teeth": {
        "meaning": "The X-ray pattern is similar to extra (supernumerary) teeth.",
        "advice": ["Show this X-ray to a dentist for confirmation.",
                   "A dentist may suggest monitoring or treatment if the teeth are crowded.",
                   "Keep the area clean; extra teeth can trap food."],
        "urgency": "Non-urgent - discuss at the next visit"},
}
DISCLAIMER = ("This is an AI screening aid for education. It is NOT a medical diagnosis. "
              "Always consult a qualified dentist.")
RED_FLAGS = ["Severe pain", "Swelling", "Fever", "Bleeding that does not stop", "Difficulty swallowing"]
CONF_THRESHOLD = 0.60


def load_info():
    with open(INFO_PATH) as f:
        return json.load(f)


def load_model():
    return tf.keras.models.load_model(MODEL_PATH, compile=False)


def check_image(file_bytes, filename):
    """Return (ok, reasons, gray_image)."""
    reasons = []
    ext = os.path.splitext(filename)[1].lower()
    if ext not in (".png", ".jpg", ".jpeg"):
        reasons.append("Only PNG or JPG files are accepted.")
    if len(file_bytes) > 10 * 1024 * 1024:
        reasons.append("File is bigger than 10 MB.")
    color = cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_COLOR)
    if color is None:
        return False, reasons + ["File is corrupt or not an image."], None
    h, w = color.shape[:2]
    if min(h, w) < 60:
        reasons.append(f"Image is too small ({w}x{h}).")
    b, g, r = [color[..., i].astype(int) for i in range(3)]
    if (abs(b - g).mean() + abs(g - r).mean()) / 2 > 25:
        reasons.append("This looks like a colour photo, not a dental X-ray.")
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    if gray.std() < 10:
        reasons.append("Image has almost no contrast (blank or too uniform).")
    return len(reasons) == 0, reasons, gray


_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def preprocess_gray(gray, size=224):
    gray = cv2.fastNlMeansDenoising(gray, None, h=7)
    gray = _clahe.apply(gray)
    return cv2.resize(gray, (size, size), interpolation=cv2.INTER_CUBIC)


def gradcam(model, x_batch, class_idx):
    grad_model = tf.keras.models.Model(model.inputs, [model.get_layer("out_relu").output, model.output])
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model([x_batch], training=False)
        score = preds[:, class_idx]
    grads = tape.gradient(score, conv_out)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.reduce_sum(conv_out[0] * weights, axis=-1).numpy()
    cam = np.maximum(cam, 0)
    cam = cam / (cam.max() + 1e-9)
    return cv2.resize(cam, (x_batch.shape[2], x_batch.shape[1]))


def overlay(gray, cam):
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(cv2.addWeighted(base, 0.6, heat, 0.4, 0), cv2.COLOR_BGR2RGB)


def recommend(condition, confidence, symptoms=()):
    info = KNOWLEDGE[condition]
    uncertain = confidence < CONF_THRESHOLD
    urgency = info["urgency"]
    flags = [s for s in symptoms if s in RED_FLAGS]
    if flags:
        urgency = "URGENT - see a dentist as soon as possible (red-flag symptom reported)"
    elif uncertain:
        urgency = "Uncertain result - please see a dentist for a proper check"
    return {"condition": condition, "confidence": confidence, "meaning": info["meaning"],
            "advice": info["advice"], "urgency": urgency, "uncertain": uncertain,
            "flags": flags, "disclaimer": DISCLAIMER}


def predict(model, classes, file_bytes, filename, symptoms=()):
    ok, reasons, gray = check_image(file_bytes, filename)
    if not ok:
        return {"ok": False, "reasons": reasons}
    size = model.input_shape[1]
    g = preprocess_gray(gray, size)
    x = np.stack([g] * 3, -1).astype("float32")[None]
    probs = model.predict(x, verbose=0)[0]
    k = int(np.argmax(probs))
    res = recommend(classes[k], float(probs[k]), symptoms)
    res.update({"ok": True, "probs": {classes[i]: float(p) for i, p in enumerate(probs)},
                "gray": g, "heatmap": overlay(g, gradcam(model, x, k))})
    return res


def build_pdf_bytes(res, age_group="Not given"):
    ref = "DX-" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    ok1, xr = cv2.imencode(".png", res["gray"])
    ok2, cm_ = cv2.imencode(".png", cv2.cvtColor(res["heatmap"], cv2.COLOR_RGB2BGR))
    ss = getSampleStyleSheet()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, topMargin=1.5 * cm, bottomMargin=1.5 * cm)
    S = [Paragraph("Dental X-ray Screening Report", ss["Title"]),
         Paragraph(f"Reference: {ref} &nbsp;&nbsp; Date: {datetime.date.today()} &nbsp;&nbsp; Age group: {age_group}", ss["Normal"]),
         Spacer(1, 10),
         Table([[RLImage(io.BytesIO(xr.tobytes()), 6.5 * cm, 6.5 * cm), RLImage(io.BytesIO(cm_.tobytes()), 6.5 * cm, 6.5 * cm)],
                ["Processed X-ray", "Grad-CAM (AI focus area)"]], colWidths=[8 * cm, 8 * cm]),
         Spacer(1, 10),
         Paragraph(f"<b>Predicted condition:</b> {res['condition']} ({res['confidence'] * 100:.1f}% confidence)", ss["Heading3"]),
         Paragraph(res["meaning"], ss["Normal"]), Spacer(1, 6),
         Paragraph(f"<b>Urgency:</b> {res['urgency']}", ss["Normal"]), Spacer(1, 6)]
    if res["flags"]:
        S += [Paragraph("<b>Symptoms reported:</b> " + ", ".join(res["flags"]), ss["Normal"]), Spacer(1, 6)]
    if res["uncertain"]:
        S += [Paragraph("<b>Note:</b> The model is not very sure about this image. Please do not rely on it.", ss["Normal"]), Spacer(1, 6)]
    t = Table([["Class", "Probability"]] + [[k, f"{v * 100:.1f}%"] for k, v in res["probs"].items()], colWidths=[8 * cm, 4 * cm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f766e")),
                           ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("GRID", (0, 0), (-1, -1), 0.5, colors.grey)]))
    S += [t, Spacer(1, 10), Paragraph("Suggested next steps (draft - needs dentist review)", ss["Heading3"])]
    S += [Paragraph("&bull; " + a, ss["Normal"]) for a in res["advice"]]
    S += [Spacer(1, 14), Paragraph(f"<i>{res['disclaimer']}</i>", ss["Normal"])]
    doc.build(S)
    return buf.getvalue(), ref
