# Safe Underwater Marine Debris Removal Using Spatial Awareness

**DSCI 521 Project Submission**  
**Team:** The Deep Sea Divers  
**Team Members:** Abhishek Radhakrishnan and Harsh Patel

## Project Overview

This project studies a gap between underwater object detection and safe robotic debris removal. A standard perception model can identify objects such as nets, bottles, fish, shells, plants, and remotely operated vehicle components, but detection alone does not indicate whether a debris item can be approached or removed without disturbing nearby marine life.

The main idea is to add **spatial and relational awareness** to the perception pipeline. Instead of treating a detected debris object as automatically safe to collect, the system examines the visible relationship between debris and nearby biological objects and identifies cases that should receive additional review before a pickup action is attempted.

The project is designed as a visual screening framework rather than a complete autonomous manipulation system. A central assumption throughout the work is that **2D overlap is evidence for closer inspection, not proof of physical contact or entanglement**.

## Core Research Questions

1. How frequently do debris and biological objects appear together or overlap in underwater imagery?
2. Can geometric features such as Intersection over Union, overlap over the smaller object, centroid distance, and edge separation identify visually suspicious debris-biota relationships?
3. Do instance segmentation masks provide more useful relationship information than bounding boxes alone?
4. Can an interpretable supervised model separate visually safe relationships from relationships that should receive additional review?
5. Can a lightweight object detector provide the first stage of an end-to-end perception pipeline for underwater debris-removal applications?

## Dataset

The project uses the **TrashCan Marine Debris Dataset (TrashCan 1.0)**, specifically the **TrashCan-Instance** version. TrashCan was released in 2020 by **Jungseok Hong, Michael Fulton, and Junaed Sattar** through the Minnesota Interactive Robotics and Vision Laboratory (IRVLab) at the University of Minnesota. The University of Minnesota team created the machine-learning dataset and annotations, but the underlying underwater imagery was not collected by the University of Minnesota. It was sourced from the **JAMSTEC E-Library of Deep-sea Images (J-EDI)** maintained by the Japan Agency for Marine-Earth Science and Technology (JAMSTEC).

This distinction is important for understanding the dataset provenance: **JAMSTEC conducted the deep-sea surveys and archived the imagery, while the TrashCan authors selected, processed, annotated, and reorganized a subset of that imagery for marine-debris perception research.**

### Dataset Origin and Collection History

JAMSTEC has operated research submersibles and remotely operated vehicles for deep-sea observation for several decades. J-EDI contains imagery from systems such as the *SHINKAI 6500* human-occupied submersible and *HYPER-DOLPHIN* ROV, together with dive information such as survey area, date, and observed biological or geological content. The TrashCan paper states that its source archive contains ROV video collected by JAMSTEC since **1982**, with the source material used for TrashCan described as being **largely from the Sea of Japan**.

Marine debris is relatively sparse compared with ordinary deep-sea footage. The TrashCan authors therefore searched the archive for videos containing visible debris and sourced the trash observations from **nearly one thousand videos of varying lengths**. Additional videos were intentionally selected to increase the diversity of biological objects represented in the final dataset.

After selecting the source videos, the authors:

1. extracted frames at approximately **one frame per second**,
2. uploaded batches of images to the Supervisely annotation platform,
3. used a team of **21 annotators**,
4. spent approximately **1,500 work hours** over several months on annotation, and
5. converted the resulting masks and labels into COCO-compatible annotations for machine-learning use.

The original annotation process used four broad concepts: `trash`, `rov`, `bio`, and `unknown`. Trash objects received additional material and instance tags, while biological objects were tagged as plants or animals and, where possible, by animal type. These tags were then reorganized into the two public TrashCan variants:

- **TrashCan-Material:** debris classes are organized mainly by material type, such as plastic, metal, paper, and similar groups.
- **TrashCan-Instance:** debris classes are organized by object identity, such as bag, bottle, can, cup, net, rope, tarp, and container.

Our project uses **TrashCan-Instance** because the physical form of an object is more directly relevant to pickup-risk reasoning. A flexible net or rope can create a different interaction geometry from a rigid can or bottle even when the two materials are not very different in a conventional object-detection setting.

### Geographic Context: Sea of Japan and Japanese Deep-Sea Waters

The TrashCan paper describes the source ROV archive used for the dataset as being largely from the **Sea of Japan**. The Sea of Japan is a semi-enclosed marginal sea bordered by the Japanese archipelago, the Korean Peninsula, and the Russian Far East, and it contains a strong vertical and seasonal environmental structure.

The Japanese Ministry of the Environment describes the southern surface layer as being influenced by the **Tsushima Warm Current**, which carries relatively warm and saline water northward. In contrast, much of the deeper Sea of Japan below roughly 300 m contains very cold **Japan Sea Proper Water**, typically around 0-1 °C. Frontal zones and seasonal mixing transport nutrients and can support high biological productivity. This creates a marine environment in which warm-water migratory species, cold-water species, benthic organisms, and deep-water fauna can occur across different depths and locations.

Examples reported by Japanese environmental sources for Sea of Japan waters include Japanese anchovy, yellowtail, mackerel, flatfish, Pacific cod, Japanese flying squid, firefly squid, and bathyal snow crabs. These examples provide ecological context for the region, but they should **not** be interpreted as a species inventory for the TrashCan images. TrashCan uses relatively coarse visual labels and does not preserve enough ecological metadata in its distributed COCO annotation tables to identify the exact habitat or species composition of every frame.

JAMSTEC also maintains the **Biological Information System for Marine Life (BISMaL)**, which integrates marine-organism occurrence and biogeographic information around Japan. Broader biodiversity studies describe Japanese waters as a marine biodiversity hotspot, with tens of thousands of described marine species and a large amount of biodiversity that remains incompletely characterized. This makes ecological context particularly relevant when considering autonomous debris removal: a robot is not operating in an empty workspace but in a visually and biologically complex habitat.

### Biological Content in the Dataset

The biological labels visible in our selected TrashCan-Instance data include fish, starfish, eels, crabs, shells, other animal categories, and plants. In the saved notebook run, the main animal categories were:

| Biological class | Annotations | Unique frames |
|---|---:|---:|
| `animal_fish` | 764 | 644 |
| `animal_starfish` | 398 | 134 |
| `animal_eel` | 343 | 259 |
| `animal_crab` | 309 | 186 |
| `animal_shells` | 249 | 139 |
| `animal_etc` | 235 | 221 |
| `plant` | 507 | 482 |

These labels are useful for computer-vision and spatial-relation analysis, but they are **not equivalent to taxonomic species identification**. For example, `animal_fish` may contain multiple species, and the visual category `plant` may include organisms or benthic structures that would require expert biological review for finer identification. Our project therefore treats these classes as perception categories rather than making species-level ecological claims.

This distinction also affects the safety objective. A geometric relationship involving a starfish, fish, crab, or plant may deserve different biological interpretation in a real deployment, but the current dataset does not provide enough ecological, behavioral, depth, or species-level metadata to support that level of decision-making. The project therefore focuses on the narrower and defensible question: **does the visible debris-biota relationship indicate that a pickup should proceed normally or receive additional review?**

### Why This Dataset Fits the Project

The dataset is useful for this project because it contains:

- **real underwater imagery** rather than laboratory-only scenes,
- variable lighting, turbidity, clutter, occlusion, and object scale,
- object-level bounding boxes and instance-segmentation masks,
- debris, ROV, and biological objects in the same visual environment,
- multiple objects within the same frame, enabling pairwise spatial analysis, and
- object-level debris categories that can be grouped into flexible, rigid, and uncertain physical forms.

At the same time, TrashCan was originally created for **object detection and instance segmentation**, not for entanglement, ecological-risk, or pickup-safety classification. Our project therefore does not treat overlap as confirmed physical contact. Instead, we derive geometric and mask-based screening features and introduce a separate manual relation-labeling stage for the safety-oriented analysis.

### Dataset Snapshot from Our Notebook

| Measure | Value |
|---|---:|
| Images loaded | 7,212 |
| Valid object annotations | 12,128 |
| Debris annotations | 6,006 |
| Animal annotations grouped as `Biota` in the saved run | 2,298 |
| Plant annotations | 507 |
| Robot/ROV annotations | 3,317 |
| Frames containing debris and the animal classes used in the current pair analysis | 505 |
| Debris-biota pairs generated in the current saved run | 1,174 |

**Data-handling note:** the current saved notebook maps classes beginning with `animal_` to `Biota`, but the TrashCan class is named simply `plant`, not `plant_*`. As a result, the 507 plant annotations are currently placed in the notebook's `Other` role instead of `Biota`. The reported 505 co-occurrence frames and 1,174 debris-biota pairs therefore describe the animal-focused relational analysis in the saved run. If plant-debris interaction is included in the final ecological definition of `Biota`, the role-mapping function should be updated and the pair statistics rerun before those results are reported as covering all biological objects.

The analysis retains the official training and validation split information and constructs unique frame identifiers so that frame-level relationships can be tracked consistently. The distributed annotation table used in this project contains image IDs, filenames, dimensions, object classes, bounding boxes, masks, and split information, but it does not retain per-frame geographic coordinates or detailed dive ecology. For that reason, the regional discussion above is **dataset provenance and ecological context**, not a claim that every image was taken at one specific Sea of Japan site.

## Project Pipeline

The final perception and screening concept is:

```text
Underwater image
      |
      v
Object detection
      |
      v
Debris-biota pairing
      |
      v
Bounding-box and segmentation-mask features
      |
      v
Relationship model
      |
      v
Relationship probability / safety screening threshold
      |
      +--------------------------+
      |                          |
      v                          v
Safe to proceed        Additional review / abort
```

This pipeline separates two different problems:

- **Detection:** Can the system locate the relevant debris and biological objects?
- **Relationship reasoning:** Given those detected objects, does their visible relationship indicate that a pickup action should receive additional review?

## Phase 1 - Exploratory Spatial Analysis

Phase 1 focused on understanding the dataset and engineering spatial features between every debris-biota pair occurring in the same frame.

### Features

The main geometric features include:

- **Intersection over Union (IoU):** overlap relative to the union of the two bounding boxes.
- **Intersection over Smaller box (IoS):** overlap relative to the smaller of the two boxes. This is useful when a small biological object is mostly covered by a larger debris box.
- **Normalized centroid distance:** image-size-normalized distance between the centers of the two objects.
- **Normalized edge gap:** shortest spatial gap between the two boxes, with negative values used for overlapping cases.
- **Object scale and area ratio:** relative object sizes within the frame.
- **Mask fill ratio:** segmentation area relative to bounding-box area.

### Phase 1 Results

The exploratory analysis produced 1,174 debris-biota pairs across 505 co-occurrence frames.

- **26.7%** of same-frame debris-biota pairs had some non-zero 2D bounding-box overlap.
- Using an exploratory **IoS threshold of 0.25**, 258 pairs were identified as high-overlap screening candidates.
- An additional 31 pairs were identified as near but non-overlapping candidates.
- In total, 289 of the 1,174 pairs, approximately **24.6%**, met at least one Phase 2 screening condition.
- When candidate rates were balanced at the debris-class/frame level, approximately **2.3%** crossed the IoS >= 0.25 reference rule.
- Flexible debris had an exploratory frame-class candidate rate of approximately **2.7%**, compared with approximately **1.2%** for rigid debris.

These numbers are screening statistics. They do not represent confirmed entanglement or physical risk.

## Phase 2 - Relation Labeling and Safety Modeling

Phase 2 converts the geometric screening framework into a supervised relationship-analysis pipeline.

### Manual Relation Labels

A stratified sample was constructed across debris classes, overlap ranges, centroid-distance ranges, object scales, and official data splits.

Each selected pair can receive one of five labels:

| Label | Meaning |
|---|---|
| `separate` | Visible separation and no reasonable evidence of direct contact |
| `near` | Visually close enough to justify caution, without visible direct contact |
| `possible_contact` | Contact or occlusion is plausible, but depth or image quality prevents confirmation |
| `clear_entanglement` | Visible evidence consistent with wrapping, trapping, hooking, or strong contact |
| `uncertain` | Relationship cannot be judged reliably from the image |

The labeling protocol intentionally prevents annotators from using the numerical IoU/IoS values as the label itself.

### Current Resolved Label Distribution

The saved notebook run contains **85 resolved relation labels**:

| Relation | Pairs |
|---|---:|
| Separate | 60 |
| Uncertain | 8 |
| Possible contact | 7 |
| Near | 5 |
| Clear entanglement | 5 |

For the binary safety-oriented model, `separate` is treated as the no-review class. `near`, `possible_contact`, and `clear_entanglement` are grouped as relationships requiring additional review. `uncertain` examples are excluded from the binary modeling stage rather than being forced into either class.

This produces 77 usable binary-modeling pairs in the current run, including 60 `separate` and 17 `needs review` examples.

### Frame-Level Data Partitions

To reduce leakage from related pairs within the same image, model partitions are created at the frame level.

| Partition | Pairs | Unique Frames | Needs-Review Rate |
|---|---:|---:|---:|
| Model fit | 32 | 30 | 15.6% |
| Threshold tuning | 10 | 10 | 10.0% |
| Final evaluation | 35 | 27 | 31.4% |

## Interpretable Relationship Models

The project compares transparent geometric threshold rules with an interpretable logistic-regression baseline.

The baseline uses features including:

- IoU and IoS,
- debris and biota coverage,
- centroid distance,
- edge gap,
- object-area ratio,
- normalized object sizes,
- mask-fill ratios,
- debris class and form,
- biological class and mobility grouping.

On the small threshold-tuning partition saved in the notebook, the geometric logistic-regression baseline achieved:

| Metric | Value |
|---|---:|
| Precision | 0.500 |
| Recall | 1.000 |
| F1 | 0.667 |
| PR-AUC | 1.000 |
| False-safe count | 0 |
| False-warning count | 1 |

These results are exploratory. The tuning partition contains only 10 examples, so the values should not be interpreted as deployment-level generalization performance.

## Segmentation-Mask Relationship Features

Bounding boxes can contain substantial background and can therefore exaggerate apparent contact. Phase 2 adds instance-mask features to represent object shape more precisely.

The mask feature stage includes:

- mask IoU,
- overlap over the smaller instance mask,
- debris-mask coverage,
- biota-mask coverage,
- normalized mask-boundary distance.

For the 50 labeled pairs processed in the saved mask-feature stage, usable segmentation features were obtained for **100%** of the pairs.

On the same small tuning partition, the mask-enhanced logistic-regression model produced:

| Metric | Value |
|---|---:|
| Precision | 1.000 |
| Recall | 1.000 |
| F1 | 1.000 |
| PR-AUC | 1.000 |
| False-safe count | 0 |
| False-warning count | 0 |

Again, these results are based on a very small tuning sample and are treated as evidence for further evaluation rather than proof of real-world safety performance.

## Object Detection Stage

A lightweight **YOLO11n** detector is included to move the project from annotation-based analysis toward an image-to-decision perception pipeline.

The detector configuration uses:

- 22 object classes from the TrashCan annotations,
- the official training and validation splits,
- 640 x 640 input images in the primary configuration,
- transfer learning from pretrained YOLO11n weights,
- validation using precision, recall, mAP50, and mAP50-95,
- a separate small-object recall analysis.

The detector is evaluated separately from the relationship model because these stages represent different error sources. A relationship model cannot evaluate a biological object that the detector failed to find.

Detector metric values are generated directly from the final training run rather than hard-coded into this README.

## Safety-Oriented Evaluation

The project gives additional attention to **false-safe errors**.

A false warning means the system requests additional review for a relationship that may actually be safe. This is inconvenient but recoverable.

A false-safe prediction is more serious: the relationship requires review, but the system predicts that it is safe to proceed.

The evaluation therefore includes:

- precision,
- recall,
- F1 score,
- PR-AUC,
- probability calibration,
- false-warning count,
- false-safe count and false-safe rate.

The reference false-safe target used in the notebook is **5%**. This is an exploratory modeling threshold, not a validated safety requirement for a deployed underwater robot.

## Visualizations Included in the Notebook

The notebook contains both exploratory and model-focused visualizations, including:

- representative object annotations from the TrashCan dataset,
- annotation count by object class,
- number of unique frames containing each class,
- top 10 most frequent object classes,
- distribution of objects per frame,
- object trends across frame groups,
- high-overlap and near-pair visual validation examples,
- precision-recall curves for the geometric relationship model,
- logistic-regression feature coefficient plots,
- comparison of geometric and mask-enhanced relationship models,
- final safety-model precision-recall, calibration, and confusion-matrix plots when the final evaluation stage is executed,
- YOLO training and validation outputs generated during detector training.

The visual validation stage is particularly important because numerical overlap alone can be misleading in underwater images with perspective ambiguity, occlusion, and loose bounding boxes.

## Key Interpretation

The main result of the project is not that a single overlap threshold can determine whether debris is safe to remove. The results instead support a layered screening approach:

1. detect debris and biological objects,
2. construct object pairs within the same frame,
3. measure their spatial relationship,
4. use segmentation masks where available,
5. estimate whether the relationship requires additional review,
6. prioritize avoiding false-safe decisions.

The system should therefore be interpreted as a **visual decision-support and safety-screening framework**, not as a validated autonomous debris-removal controller.

## Limitations

Several limitations remain important:

1. The analysis is based on 2D imagery, so overlap can result from perspective or occlusion rather than physical contact.
2. Bounding boxes are coarse approximations of object shape.
3. Manual relationship labels remain subjective, especially around `near`, `possible_contact`, and `uncertain` cases.
4. The labeled relationship dataset is relatively small and class-imbalanced.
5. Verified temporal tracking information is not available in the current annotation table.
6. Detector errors propagate to the relationship stage.
7. Segmentation quality can be difficult for thin nets, ropes, occluded animals, and low-contrast objects.
8. The project does not model depth, grasp force, debris tension, water currents, material strength, or animal motion.
9. No real-world robot pickup experiments are included.

Future work would therefore require depth sensing, validated temporal tracking, manipulation-aware risk modeling, larger independently labeled relation datasets, and testing on an actual underwater robotic platform.

## Repository Contents

A clean submission repository can be organized as:

```text
.
├── README.md
├── DeepSeaDivers_DSCI521_Project.ipynb
├── DeepSeaDivers_DSCI521_Presentation.pptx
└── phase2_outputs/                  # Optional generated results/models
    ├── detector_runs/
    ├── trashcan_yolo_detection/
    └── relation-label CSV files
```

The dataset itself does not need to be committed to GitHub. The notebook can locate/download the public TrashCan dataset through `kagglehub`, or a local dataset path can be supplied using the `TRASHCAN_ROOT` environment variable.

## Running the Notebook

The notebook can be run in Jupyter-compatible environments, including the VS Code Notebook Editor.

A typical Python environment requires:

```text
numpy
pandas
scipy
matplotlib
seaborn
pillow
scikit-learn
pycocotools
pyyaml
kagglehub
ultralytics
ipykernel
ipywidgets
torch
torchvision
```

Python 3.12 was used for the local Windows GPU workflow. A CUDA-enabled PyTorch installation is recommended for the detector-training section. Earlier EDA, feature-engineering, labeling, and logistic-regression sections can run without a GPU.

### Execution Note

Phase 2 contains a manual annotation checkpoint. A completely fresh `Run All` execution can stop at this stage until the relation-label CSV files are completed. Once labels have been saved, the downstream modeling cells can reload those files and continue.

## References

1. Hong, J., Fulton, M., & Sattar, J. (2020). *TrashCan: A Semantically-Segmented Dataset towards Visual Detection of Marine Debris*. arXiv:2007.08097. https://arxiv.org/abs/2007.08097
2. Minnesota Interactive Robotics and Vision Laboratory. *TrashCan dataset resource page*. https://irvlab.cs.umn.edu/resources/trashcan
3. Japan Agency for Marine-Earth Science and Technology (JAMSTEC). *JAMSTEC E-Library of Deep-sea Images (J-EDI)*. https://www.godac.jamstec.go.jp/jedi/e/
4. JAMSTEC. *Biological Information System for Marine Life (BISMaL)*. https://www.godac.jamstec.go.jp/bismal/e/
5. Ministry of the Environment, Government of Japan. *Sea of Japan, Tsushima Current waters: Ecologically or Biologically Significant Marine Areas*. https://www.env.go.jp/en/nature/biodic/kaiyo-hozen/kaiiki/hyoso/415.html
6. Fujikura, K., Lindsay, D. J., Kitazato, H., Nishida, S., & Shirayama, Y. *Marine biodiversity in Japanese waters / Japan as a marine biodiversity hotspot*. JAMSTEC-hosted resource. https://www.jamstec.go.jp/jcoml/reference/Biodiversity_in_Japan.pdf
7. Scikit-learn documentation. Logistic regression, model evaluation, probability calibration, and grouped validation.
8. Ultralytics documentation. YOLO object detection training, validation, and custom datasets.
9. Cohen, J. (1960). A coefficient of agreement for nominal scales. *Educational and Psychological Measurement*, 20(1), 37-46.

## Submission Context

This repository contains the project materials submitted for **DSCI 521** by **Abhishek Radhakrishnan and Harsh Patel**. The notebook documents the data analysis, feature engineering, manual relation-labeling workflow, relationship modeling, detector pipeline, safety-oriented evaluation, and limitations. The presentation summarizes the same work for the course project presentation.
