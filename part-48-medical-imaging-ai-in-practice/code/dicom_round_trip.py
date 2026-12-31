"""DICOM in, a prediction, DICOM out: the way of one X-ray through our small AI service.

1. We make a DICOM file with an invented patient from an open X-ray (in a hospital, the PACS sends it).
2. Our colleague looks at it.
3. We write a new DICOM file for the same patient and the same visit, with the coloured map and the result.
4. We write the same result as FHIR (JSON), and as an old HL7 message.

How to run it:   pip install pydicom
                 python dicom_round_trip.py
What you should see: patient.dcm, result.dcm, result.json and result.hl7, and what is inside them.
"""
import datetime
import json
import os

import numpy as np
import pydicom
from PIL import Image
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from colleague import Colleague, heart_ratio

HERE = os.path.dirname(os.path.abspath(__file__))
KINDS = {"Computed Radiography": ("1.2.840.10008.5.1.4.1.1.1", "CR"),       # an X-ray
         "Secondary Capture": ("1.2.840.10008.5.1.4.1.1.7", "OT")}          # a picture that a computer has made
ai, ratio = Colleague(), None


def new_file(kind):
    """An empty DICOM file of one kind, with its own new number and the time of today."""
    uid, modality = KINDS[kind]
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID = uid, generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
    file.SOPClassUID, file.SOPInstanceUID = uid, meta.MediaStorageSOPInstanceUID
    file.SeriesInstanceUID, file.Modality = generate_uid(), modality
    now = datetime.datetime.now()
    file.ContentDate, file.ContentTime = now.strftime("%Y%m%d"), now.strftime("%H%M%S")
    return file


def put_pixels(file, pixels):
    """Writes a grey picture (height x width) or a colour picture (height x width x 3) into a DICOM file."""
    colour = pixels.ndim == 3
    file.Rows, file.Columns = pixels.shape[:2]
    file.SamplesPerPixel = 3 if colour else 1
    file.PhotometricInterpretation = "RGB" if colour else "MONOCHROME2"
    if colour:
        file.PlanarConfiguration = 0
    file.BitsAllocated = file.BitsStored = 8
    file.HighBit, file.PixelRepresentation = 7, 0
    file.PixelData = pixels.astype(np.uint8).tobytes()


def make_patient():
    """An open X-ray gets an invented patient, and becomes patient.dcm."""
    xray = np.asarray(Image.open(os.path.join(HERE, "..", "data", "xrays", "heart_1.jpg")).convert("L"))
    file = new_file("Computed Radiography")
    file.PatientName, file.PatientID, file.PatientBirthDate = "CAT^WINSTON", "CAT-0048", "20200401"
    file.StudyInstanceUID, file.StudyDate, file.BodyPartExamined = generate_uid(), "20261231", "CHEST"
    put_pixels(file, xray)
    file.save_as("patient.dcm")


def colleague(pixels):
    """Our model looks at the pixels. It gives back the score for "the heart is too big"."""
    global ratio, painted
    answers, drawn = ai(pixels)
    ratio = heart_ratio(drawn)[0]
    painted = np.stack([np.asarray(Image.fromarray(pixels).resize((512, 512)), np.float32)] * 3, -1)
    for value, paint in ((1, (54, 214, 255)), (2, (255, 120, 104))):
        painted[drawn == value] = 0.55 * painted[drawn == value] + 0.45 * np.array(paint)
    return float(answers[2])


make_patient()

# ---- the part that the video shows ----
picture = pydicom.dcmread("patient.dcm")
score = colleague(picture.pixel_array)

note = new_file("Secondary Capture")
note.PatientID = picture.PatientID
note.StudyInstanceUID = picture.StudyInstanceUID
note.ImageComments = f"Heart too big: {score:.2f}"
put_pixels(note, painted)                           # the picture with the coloured map
note.PatientName, note.PatientBirthDate = picture.PatientName, picture.PatientBirthDate
note.SeriesDescription = "AI result, not checked by a doctor yet"
note.save_as("result.dcm")

# ---- the same result in the two other languages of a hospital ----
fhir = {"resourceType": "Observation", "status": "preliminary",
        "code": {"text": "The heart is too big"},
        "subject": {"reference": f"Patient/{picture.PatientID}"},
        "valueQuantity": {"value": round(score, 2)},
        "component": [{"code": {"text": "heart ratio"}, "valueQuantity": {"value": round(float(ratio), 2)}}]}
with open("result.json", "w") as f:
    json.dump(fhir, f, indent=2)
hl7 = ["MSH|^~\\&|COLLEAGUE|NIGHT|PACS|HOSPITAL|202612310302||ORU^R01|0048|P|2.5",
       f"PID|1||{picture.PatientID}||{picture.PatientName}||{picture.PatientBirthDate}|",
       f"OBX|1|NM|HEART^The heart is too big||{score:.2f}||||||P"]
with open("result.hl7", "w") as f:
    f.write("\n".join(hl7) + "\n")

check = pydicom.dcmread("result.dcm")
print("the same patient:", check.PatientName, check.PatientID == picture.PatientID)
print("the same visit:  ", check.StudyInstanceUID == picture.StudyInstanceUID)
print("the result:      ", check.ImageComments)
print("the picture:     ", check.pixel_array.shape)
print("\nFHIR\n" + json.dumps(fhir, indent=2))
print("\nHL7\n" + "\n".join(hl7))
