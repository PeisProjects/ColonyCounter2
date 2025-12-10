# main.py - Version 2.0: Sendet Bild und Zählung zurück

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import Response  # <-- Neu: Zum Senden des Bildes
from ultralytics import YOLO
import io
from PIL import Image

# ------------------------------------------------------------------
# 1. MODELLPFAD UND INITIALISIERUNG
# ------------------------------------------------------------------

MODEL_PATH = "best_model.pt"

# Initialisiere FastAPI (nur einmal!)
app = FastAPI(title="Mikrobielle Kolonienzähl-API")

# ... (Model Loading bleibt gleich) ...
try:
    model = YOLO(MODEL_PATH)
    print(f"YOLO-Modell erfolgreich von {MODEL_PATH} geladen.")
except Exception as e:
    print(f"FATALER FEHLER: Das YOLO-Modell konnte nicht geladen werden! Fehler: {e}")
    model = None


# ----------------------------------------------------
# 2. INFERENZ-ROUTE
# ----------------------------------------------------

@app.post("/analyze_colonies")
async def analyze_colonies(file: UploadFile = File(...)):
    """
    Empfängt ein Bild, führt die YOLO-Inferenz durch und gibt das ANNOTIERTE BILD zurück.
    """

    if model is None:
        raise HTTPException(status_code=500, detail="Der Inferenz-Service ist nicht verfügbar.")

    # 1. Bilddaten lesen
    image_bytes = await file.read()

    # 2. Bilddaten in PIL-Format umwandeln
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Hochgeladene Datei ist kein gültiges Bildformat.")

    # 3. INFERENZ DURCHFÜHREN
    # 'save=True' wird NICHT benötigt, da wir es direkt im Speicher verarbeiten
    results = model(image, conf=0.25, verbose=False)

    # 4. YOLO-Funktion: Annotation des Bildes
    # 'results[0].plot()' zeichnet die Bounding Boxes auf das Bild
    annotated_image = results[0].plot()  # numpy array (BGR)

    # 5. Konvertiere das annotierte numpy-Array zurück in ein PIL Image (RGB)
    annotated_image_pil = Image.fromarray(annotated_image[..., ::-1])  # Konvertierung von BGR (YOLO-Output) zu RGB

    # 6. Speichere das annotierte Bild in einem Bytes-Stream (im Speicher)
    img_byte_arr = io.BytesIO()
    # Wähle das gewünschte Ausgabeformat (z.B. JPEG oder PNG)
    annotated_image_pil.save(img_byte_arr, format='PNG')

    # Zähle die Kolonien, bevor wir das Bild senden
    colony_count = len(results[0].boxes) if results and results[0].boxes is not None else 0

    # 7. Sende das Bild und die Zählung zurück (als Header oder als Teil eines JSON-Objekts)
    # WIR SENDEN EINFACH DIE RAW-BILDDATEN ZURÜCK, ABER FÜGEN DIE ZÄHLUNG ALS HEADER HINZU!

    return Response(
        content=img_byte_arr.getvalue(),
        media_type="image/png",
        headers={"X-Colony-Count": str(colony_count)}  # Zählung im Header senden
    )