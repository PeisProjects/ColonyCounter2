# frontend_app.py - Version 2.0: Empfängt annotiertes Bild und Zählung
import streamlit as st
import requests
import io
from PIL import Image

# Die URL zu deinem laufenden FastAPI-Endpunkt
FASTAPI_URL = "http://127.0.0.1:8000/analyze_colonies"

st.set_page_config(page_title="Kolonienzähler App-Simulation", layout="wide")

st.title("🔬 Automatische Kolonienzählung mit Bounding Boxes")
st.subheader("Simulierte App")

# --- Bildaufnahme / Upload ---
uploaded_file = st.file_uploader(
    "1. Foto aufnehmen/hochladen",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    # --- Aufteilung in zwei Spalten: Originalbild vs. Analyseergebnis ---
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Originalbild")
        # Das Bild aus dem Upload anzeigen
        image_bytes = uploaded_file.read()
        st.image(image_bytes, caption="Hochgeladene Agarplatte", width='stretch')

    # --- Senden des Bildes zur Analyse ---
    if st.button("2. Kolonien analysieren", type="primary"):
        with st.spinner("Sende Bild zur Inferenz an das YOLO-Backend..."):

            # Setze den Pointer des Uploads zurück, falls es mehrfach gesendet wird
            uploaded_file.seek(0)

            # Bereite die Datei für den POST-Request vor
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}

            try:
                # Sende die Anfrage an den FastAPI-Server
                response = requests.post(FASTAPI_URL, files=files)

                # --- Ergebnisverarbeitung ---
                if response.status_code == 200 and response.headers['content-type'] == 'image/png':

                    # 1. BILD EMPFANGEN
                    # Die rohen Bild-Bytes empfangen
                    annotated_image_bytes = response.content

                    # 2. ZÄHLUNG EMPFANGEN (aus dem HTTP-Header)
                    count_str = response.headers.get("X-Colony-Count", "N/A")

                    # 3. ANZEIGE
                    with col2:
                        st.subheader("Analyseergebnis (Modell)")
                        st.image(
                            annotated_image_bytes,
                            caption="Erkannte Kolonien (rote Boxen)",
                            width='stretch'
                        )
                        st.success("✅ Analyse abgeschlossen!")
                        st.metric(label="Erkannte Kolonien", value=count_str)

                elif response.status_code == 400:
                    st.error(f"❌ Fehler bei der Analyse: {response.json().get('detail')}")
                else:
                    st.error(f"❌ Unerwarteter Fehler. Statuscode: {response.status_code}")
                    st.text(f"Header: {response.headers}")

            except requests.exceptions.ConnectionError:
                st.error(
                    f"❌ Verbindung fehlgeschlagen. Ist der FastAPI-Server unter `{FASTAPI_URL}` gestartet?"
                )
            except Exception as e:
                st.error(f"Ein unerwarteter Fehler ist aufgetreten: {e}")

st.markdown("---")
