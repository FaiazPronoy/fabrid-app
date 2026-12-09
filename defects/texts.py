TITLE = "Fabric defect inspection"

INTRO = (
    "Take or upload a photo of fabric, choose a model and press Analyse. The models look for "
    "four defect types: needle mark, hole, missing yarn and stain."
)

LIMITS = (
    "YOLOv8m-seg and FabriMSSA-Net were trained on FabriD_final (2114 training photos) and "
    "FabriD Hybrid on an older export, so accuracy drops on fabric, lighting or cameras that "
    "differ from them. Defects can be missed and marks can be wrong. "
    "Treat the results as an aid for a human inspector, not as a final inspection."
)

HISTORY_NOTE = (
    "History is kept for this browser session only, on the server's disk, and is lost when "
    "the server restarts."
)
