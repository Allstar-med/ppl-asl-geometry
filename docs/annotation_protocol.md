---
title: "Supplementary Information"
---

# Supplementary Note 1. Expert annotation protocol

**Version:** 1.1 (28 November 2026). Version 1.0, issued on 23 August 2026, was used for all annotations; version 1.1 revises only the explanatory anatomical and operative text and adds supporting references. Boundaries, exclusions and instructions are unchanged.
**Scope:** independent, blinded annotation of the hepatorenal (HR) and splenorenal (SR) regions by three surgeons on 40 AMOS abdominal CT examinations
**Software:** 3D Slicer (≥ 5.6; the same version for all annotators)

## 1. Purpose and instructions to annotators

The study measures how consistently surgeons identify defined anatomical regions on preoperative CT. Each annotator was asked to outline, from their own surgical-anatomical experience, the tissue interposed between the two organs that they would enter and develop at operation.

- There is no reference answer; the study measures clinical judgement.
- Annotators did not discuss cases with one another.
- Automatic segmentations, IOPR outputs and previous annotations were not available to annotators.
- A level or case that could not be judged was to be marked non-assessable rather than drawn.

Each annotator received the same 40 examinations and annotated two regions per examination (80 annotations). A region that could not be assessed in a case was submitted empty and explained in the QC record.

## 2. Anatomical definitions

### 2.1 Hepatorenal region (HR; hepatorenal recess, Morison's pouch)

The interface between the liver and the right kidney is a layered structure. From anterior to posterior it comprises: hepatic parenchyma → visceral peritoneum of the inferior (visceral) hepatic surface → hepatorenal recess (potential peritoneal space) → parietal peritoneum → anterior pararenal fat → anterior renal (Gerota) fascia → perirenal fat → renal capsule → renal parenchyma.

**Region to outline:** all interposed tissue from the posterior limit of the visceral peritoneum of the liver to the anterior limit of the right anterior renal fascia, that is, both peritoneal layers and the fat between them. This is the plane exposed when the right liver is mobilized, a step in which the hepatorenal, right coronary and triangular ligaments are divided, and during transperitoneal right adrenalectomy (main-text refs 10, 11).

| Limit | Definition |
|---|---|
| Cranial | Most cranial level at which the visceral surface of the liver abuts the upper pole of the right kidney (or the right adrenal gland) |
| Caudal | Lower pole of the right kidney or lower hepatic margin, whichever occurs first |
| Medial | Right border of the inferior vena cava / lateral border of the second part of the duodenum |
| Lateral | Level at which liver and kidney separate laterally and are replaced by lateral abdominal-wall fat |

**Excluded structures:** right adrenal gland, second part of the duodenum, hepatic flexure, inferior vena cava and right hepatic vein. Where one of these is interposed, the outline follows its surface and does not include it.

### 2.2 Splenorenal region (SR; splenorenal / lienorenal ligament)

The splenorenal ligament is a two-layered peritoneal fold, derived from the dorsal mesogastrium, that is reflected from the front of the left kidney to the splenic hilum. It carries the distal splenic vessels and, in some individuals, the pancreatic tail (main-text refs 2, 9). Layers: splenic parenchyma → visceral peritoneum → ligament (pancreatic tail, splenic artery and vein, fat) → peritoneum → Gerota fascia → left renal parenchyma.

**Region to outline:** the interposed tissue plane between the medial (hilar) surface of the spleen and the anteromedial surface of the left kidney. This is the plane entered when the spleen is mobilized at splenectomy and during transperitoneal left adrenalectomy, in which the splenorenal ligament is divided (main-text refs 11, 12).

| Limit | Definition |
|---|---|
| Cranial | Most cranial level at which hilar vessels enter the splenic parenchyma |
| Caudal | Lower pole of the spleen or of the left kidney, whichever occurs first |
| Medial | Lateral border of the main splenic artery and vein |
| Lateral | Level at which spleen and left kidney separate laterally |

**Pancreatic tail.** The pancreatic tail reaches the splenic hilum in some individuals. When pancreatic tissue was visible at a level, the pancreatic parenchyma was excluded, and the tissue planes anterior and posterior to the tail were outlined by following its contour. A level at which the tail filled the splenorenal interval with no identifiable plane was marked non-assessable.

**Excluded structures:** pancreatic parenchyma, main splenic artery and vein, splenic flexure of the colon and left adrenal gland.

## 3. Software settings (identical for all annotators)

- 3D Slicer, the same version for all annotators; the same display throughout.
- Window: Slicer preset CT-Abdomen (width 350 HU, level 40 HU). Temporary adjustment to identify structures was allowed, but every case was re-checked at the preset before completion.
- Segment Editor: Paint tool, 2-D brush (sphere brush off), brush size in mm, editing in 3-D views off, editable area "Everywhere", "Overwrite none".
- **Not permitted:** Threshold, Grow from seeds, Fill between slices, and Islands (keep largest component). These tools impose non-human geometric regularity and would confound the measurement of human judgement; they are also unsuitable for these low-contrast targets.
- Orientation: annotation on axial images, followed by review in the coronal and sagittal planes to correct craniocaudal continuity. The submitted annotation was required to be continuous across levels.

## 4. Per-case workflow

For each case and each region: (1) load the case CT; (2) apply the CT-Abdomen preset; (3) create a segmentation with one segment per region; (4) review all levels before drawing; (5) paint level by level; (6) review in the coronal and sagittal planes; (7) inspect the 3-D rendering for continuity and isolated fragments; (8) export (Section 6); (9) complete the QC record (Section 7).

## 5. Special situations

| Situation | Rule |
|---|---|
| Organs not adjacent at a level, with abundant fat between them | Outline the interposed tissue within the anatomical limits; if the gap is too large to assign the level, mark it non-assessable |
| Organs in direct contact with no visible interval | Outline the thinnest identifiable boundary; if none can be identified, mark the level non-assessable |
| Respiratory-motion artefact | Outline the identifiable part; record image quality as "poor" |
| Absent kidney or absent spleen on the relevant side (e.g., after nephrectomy or splenectomy) | Mark the region non-assessable for the whole case and record the reason |
| Severe hepatic steatosis obscuring the liver margin | Annotate normally; record "difficult liver boundary" |
| Mass displacing normal anatomy | Annotate the anatomy as displaced; record in QC notes |
| Case that cannot be judged | Submit an empty annotation and record the reason |

A "non-assessable" mark is a valid data point, not an annotation failure.

## 6. Export and file naming (as implemented)

Each annotator saved one Slicer segmentation file per case (`.seg.nrrd`), exported on the geometry of the case's source CT and named by AMOS case identifier (e.g., `amos_0035.seg.nrrd`). The file contained one segment per region. Segment names were `HR_plane` / `SR_plane` (annotator C) and `Hepatorenal Recess` / `Splenorenal Ligament` (annotators A and B). Before analysis these were mapped to HR and SR by exact name (the repository manifest). The geometry of every file was verified against the reference CT before analysis.

## 7. Quality-control record

For each case and region the annotator recorded: case ID, annotator code, region (HR/SR), date, Slicer version, annotation time, image quality (good / fair / poor), non-assessable levels (if any), whether the whole region was non-assessable (with reason), and free-text remarks. Case-level QC remarks are summarized in the repository QC record (e.g., amos_0057: no spleen in the AMOS reference labels, SR non-assessable).
