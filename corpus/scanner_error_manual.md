---
doc_id: ASTER-OM-64
title: Aster CT-64 Operator Manual, Error Codes
version: rev D
source: SharePoint / Vendor manuals
note: SYNTHETIC DEMO DOCUMENT. The Aster CT-64 is a fictional scanner invented for the ScanSaathi prototype.
---

## 9.2 E-3207 Tube arc detected, repeated [page 142]
Meaning: the X-ray tube reported more than three arc events inside ten minutes. Operator steps: finish or abort the current series, do not start a new patient, run the tube conditioning warm-up from the service menu once. If E-3207 returns after warm-up, the scanner is down: stop scanning and raise a fault ticket to the vendor service desk with the code, the time of first occurrence and whether a patient was on the table. Do not power-cycle the gantry more than once.

## 9.3 E-1104 Gantry cooling flow low [page 143]
Meaning: coolant flow to the gantry heat exchanger is below limit. Operator steps: check that the chiller is running and the chiller room is not overheated; the scanner allows the current series to finish. If the code persists for more than five minutes, stop scanning to protect the tube and raise a fault ticket. Scanning may resume when the code clears and stays clear for ten minutes.

## 9.5 E-2051 Table position encoder fault [page 145]
Meaning: the table position reading is inconsistent. Operator steps: do not move the table with a patient on it using the console; use the manual release to bring the patient out. The scanner is down. Raise a fault ticket and note the table position shown on the gantry display.

## 9.7 E-4410 Detector calibration expired [page 147]
Meaning: the daily air calibration is older than 24 hours. Operator steps: remove everything from the gantry bore and run air calibration from the daily QA menu; it takes about six minutes. This is not a fault. Raise a ticket only if calibration fails twice.

## 9.9 E-0933 Reconstruction server unreachable [page 149]
Meaning: the console cannot reach the image reconstruction server. Operator steps: acquired raw data is safe on the console for 48 hours. Check the network cable on the recon cabinet and restart the recon service from the system menu. If it does not reconnect in ten minutes, raise a fault ticket; scanning can continue for emergencies but images will not reach PACS until the server is back.
