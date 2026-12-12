# Annotation protocol — olive peacock spot leaf and lesion polygons (final version)

Written before annotation and revised once, after the 30-leaf pilot: the `unsure` rule ("hesitating whether it is a lesion
at all") replaced a rule based on spots "visible only after contrast enhancement", and a planned "not peacock spot" flag was
dropped.

## Tool

X-AnyLabeling v4.1.0 with Segment Anything 2.1 (Small), running locally; polygons saved as LabelMe JSON next to each image.
Each batch folder holds 30 leaves (20 in the last) under neutral names, shuffled across sources and classes.

1. **Check the leaf outline first.** About 80 % of images come with an automatic leaf outline (label `leaf`, description
   `auto`). If it misses part of the leaf or includes a shadow, delete it and redo it with SAM2. No outline: click the leaf
   with SAM2 and label it `leaf`.
2. **One spot at a time:** a positive click inside the spot, accept as polygon, label `lesion`. Several clicks before one
   acceptance merge spots into one shape.
   - Spilled onto healthy tissue: negative click there. Missed a part: another positive click.
   - Small or faint spot: try a box drawn around it before going manual.
3. **SAM2 fails:** draw the polygon by hand around the spot, label `lesion`.
4. Save before moving to the next image.

## Rules

| | Rule |
| --- | --- |
| `leaf` | Whole leaf blade, lesions included. Stalk in or out doesn't matter |
| Leaf shadow | **Not** leaf. The most common outline error (the automatic outline and SAM2 both grab it) |
| `lesion` | The **dark / grey dead spot** only. One polygon per spot. Touching spots that merged → one polygon |
| Yellow halo | **Not** lesion |
| Fuzzy edge | Put the line where the spot clearly ends; same way on every leaf |
| `unsure` | Only when hesitating **whether it is a lesion at all** (not about its edge): label `lesion`, description `unsure` |
| Brightness / contrast | Allowed freely in the viewer — they change only the view |
| Small light-brown dots | Not lesion (insect or mechanical marks) |
| Brown, yellow or dying leaf | Outline the clear dark spots as usual, no flag |
| Leaf cut by the photo edge | Outline the visible part |
| Dark photo | Best effort, about 5 minutes maximum, then a note in the image description |
| Healthy leaf | Check there are no spots; leave only the `leaf` outline |
| Tiny spots | Outline every spot visible when zoomed in. Below that, skip |

## Checks after each batch

Exactly one `leaf` polygon; only the labels `leaf` and `lesion` and the descriptions `auto` and `unsure`; every lesion
inside the leaf; no swapped labels (lesion-sized leaves or leaf-sized lesions). Swapped labels were renamed; other problems
went back to the annotator. Each batch was then reviewed on contrast-enhanced contact sheets, and suspected misses were
checked at full resolution before being corrected.
